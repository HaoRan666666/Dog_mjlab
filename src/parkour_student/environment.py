"""Extreme Parkour camera on the existing MJLab depth lifecycle and ring."""

import math
from dataclasses import dataclass, fields, replace

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.utils.spaces import Box, batch_space
from torch.nn import functional as F

from src.perception.depth_camera import (
  make_depth_camera_sensor_cfg, rotation_matrix_to_xyzw, torso_from_optical_rotation,
)
from src.perception.depth_observation import DepthObservationEnv, DepthObservationEnvCfg
from src.perception.instinct_direct_depth import (
  DEPTH_NOISE_PROFILE, DirectDepthConfig, DirectDepthRuntime, apply_depth_noise, raycast_ranges_to_image_plane,
)
from src.tasks.extreme_parkour.gap.config import gap_teacher_env_cfg
from src.terrains.extreme_parkour_gap import LEVELS, parkour_gap_terrain_cfg

IMAGE_SHAPE = (1, 58, 87)
CAMERA_INTERVAL = 5


@dataclass(frozen=True)
class ParkourDepthConfig(DirectDepthConfig):
  processing_profile: str = "extreme_parkour_phase2"
  width: int = 106
  height: int = 60
  horizontal_fov_deg: float = 87.0
  vertical_fov_deg: float = math.degrees(2 * math.atan(60 / 106 * math.tan(math.radians(87 / 2))))
  max_distance: float = 2.0
  crop: tuple[int, int, int, int] = (0, 2, 4, 4)
  history_length: int = 2
  history_skip_frames: int = 1
  num_output_frames: int = 1
  position_error: float = 0.0
  angle_error_rad: float = 0.0
  angle_error_rpy_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
  installation_frame: str = "camera_link"
  include_geom_groups: tuple[int, ...] = (0,)
  exclude_parent_body: bool = True
  mount_body: str = "base_link"
  mount_pos: tuple[float, float, float] = (0.27, 0.0, 0.03)
  optical_quat_torso_xyzw: tuple[float, float, float, float] = tuple(
    rotation_matrix_to_xyzw(torso_from_optical_rotation(30)).tolist()
  )

  @property
  def output_width(self) -> int:
    return IMAGE_SHAPE[2]

  def validate(self) -> None:
    if (self.height, self.width, self.crop) != (60, 106, (0, 2, 4, 4)):
      raise ValueError("Parkour depth requires 60x106 rays and the official crop.")
    if self.observation_shape != IMAGE_SHAPE or self.history_length != 2:
      raise ValueError("Parkour depth requires one 58x87 output and a two-frame ring.")
    if (self.min_distance, self.max_distance) != (0.0, 2.0):
      raise ValueError("Parkour depth requires the 0–2 m range.")
    if self.noise_profile not in ("none", DEPTH_NOISE_PROFILE):
      raise ValueError(f"Unknown Parkour depth noise profile: {self.noise_profile}")


DEFAULT_DEPTH_CFG = ParkourDepthConfig()
NOISY_DEPTH_CFG = replace(DEFAULT_DEPTH_CFG, noise_profile=DEPTH_NOISE_PROFILE)
ORIGINAL_DEPTH_CFG = replace(
  DEFAULT_DEPTH_CFG,
  angle_error_rpy_rad=(0.0, math.radians(5), 0.0),
  optical_quat_torso_xyzw=tuple(rotation_matrix_to_xyzw(torso_from_optical_rotation(0)).tolist()),
)


class ParkourDepthRuntime(DirectDepthRuntime):
  output_dtype = torch.float32
  bytes_per_value = 4

  def current_frame(self, sensor, env_ids: torch.Tensor | None = None) -> torch.Tensor:
    distances = sensor.data.distances
    if env_ids is not None:
      distances = distances[env_ids]
    metric = raycast_ranges_to_image_plane(distances, self.camera, invalid_to_max=True)
    crop = metric[:, :-2, 4:-4]
    if self.enable_noise:
      crop = apply_depth_noise(crop).clamp(0, self.cfg.max_distance)
    frame = F.interpolate(crop[:, None], size=IMAGE_SHAPE[1:], mode="bicubic", align_corners=False)[:, 0]
    frame = frame * 0.5 - 0.5
    if env_ids is None:
      self._processed_frame.copy_(frame)
    else:
      self._processed_frame[env_ids] = frame
    return frame


def _depth_image(env) -> torch.Tensor:
  if hasattr(env, "_depth_obs"):
    return env._depth_obs
  return torch.zeros(env.num_envs, *IMAGE_SHAPE, device=env.device)


def _depth_frame_info(env) -> torch.Tensor:
  if hasattr(env, "_depth_frame_info"):
    return env._depth_frame_info
  return torch.zeros(env.num_envs, 2, device=env.device, dtype=torch.long)


class ParkourDepthEnv(DepthObservationEnv):
  """Reuse reset/step and sampling hooks with a Student-only float camera."""

  def __init__(self, cfg: DepthObservationEnvCfg, device: str, **kwargs):
    depth = cfg.pb_depth
    camera = replace(depth.camera_config(), name="parkour_gap_depth")
    sensor = make_depth_camera_sensor_cfg(
      camera, raycast_max_distance=depth.raycast_max_distance,
      exclude_parent_body=depth.exclude_parent_body,
      angle_error_rpy_rad=depth.angle_error_rpy_rad, installation_frame=depth.installation_frame,
    )
    scene = replace(cfg.scene, sensors=(*(cfg.scene.sensors or ()), sensor))
    # The parent constructor fixes the Stairs camera to uint8. Reuse its
    # reset/step methods and ring, but construct this task's float camera here.
    ManagerBasedRlEnv.__init__(self, replace(cfg, scene=scene), device, **kwargs)
    self.depth_sensor = self.scene.sensors[camera.name]
    self.depth_runtime = ParkourDepthRuntime(
      self.num_envs, device, depth, enable_noise=cfg.depth_noise and depth.noise_profile == DEPTH_NOISE_PROFILE,
      fixed_delay_frames=1,
    )
    self._depth_frame_info = _depth_frame_info(self)
    self.sim.forward()
    self.sim.sense()
    self._refresh_depth(reset_ids=torch.arange(self.num_envs, device=self.device))

  def _configure_gym_env_spaces(self):
    ManagerBasedRlEnv._configure_gym_env_spaces(self)
    # Bicubic interpolation may overshoot the nominal [-0.5, 0.5] range.
    self.single_observation_space.spaces["depth_image"] = Box(
      shape=IMAGE_SHAPE, low=-1.0, high=1.0, dtype="float32",
    )
    self.single_observation_space.spaces["depth_frame_info"] = Box(
      shape=(2,), low=0, high=torch.iinfo(torch.long).max, dtype="int64",
    )
    self.observation_space = batch_space(self.single_observation_space, self.num_envs)

  def _reset_idx(self, env_ids):
    # Keep the mounting pose across episodes, including the original randomized calibration.
    ManagerBasedRlEnv._reset_idx(self, env_ids)
    self._depth_reset_ids = env_ids

  def _refresh_depth(self, *, advance=False, reset_ids=None):
    sample = advance and self.common_step_counter % CAMERA_INTERVAL == 0
    resetting = reset_ids is not None and reset_ids.numel() > 0
    if not sample and not resetting:
      return
    super()._refresh_depth(advance=sample, reset_ids=reset_ids)
    if sample:
      self._depth_frame_info[:, 0] += 1
    if resetting:
      if not sample:
        self._depth_frame_info[reset_ids, 0] += 1
      self._depth_frame_info[reset_ids, 1] += 1

  def reset(self, *, seed=None, env_ids=None, options=None):
    obs, extras = super().reset(seed=seed, env_ids=env_ids, options=options)
    obs["depth_frame_info"] = self._depth_frame_info.clone()
    return obs, extras

  def step(self, action):
    result = super().step(action)
    result[0]["depth_frame_info"] = self._depth_frame_info.clone()
    return result


def student_env_cfg(
  *, num_envs: int, seed: int, play: bool = False, columns: int | None = None,
  terrain_level: int | None = None, speed: float | None = None, nconmax: int | None = None,
  depth_cfg: ParkourDepthConfig = DEFAULT_DEPTH_CFG, stones: bool = False,
) -> DepthObservationEnvCfg:
  if stones:
    from src.tasks.extreme_parkour.stones.config import stones_teacher_env_cfg
    from src.terrains.extreme_parkour_stones import original_target, training_curriculum

    if terrain_level is not None and not 0 <= terrain_level < len(training_curriculum):
      raise ValueError(f"Stones terrain level must be between 0 and {len(training_curriculum) - 1}.")
    base = stones_teacher_env_cfg(
      play=play, columns=1 if columns is None else columns,
      curriculum=not play and terrain_level is None,
      target=original_target if terrain_level is None else training_curriculum[terrain_level],
    )
  else:
    base = gap_teacher_env_cfg(play=play, columns=columns)
  base.seed = seed
  base.scene.num_envs = num_envs
  terrain = base.scene.terrain
  assert terrain is not None and terrain.terrain_generator is not None
  terrain.terrain_generator.seed = seed
  if not stones and terrain_level is not None:
    if not 0 <= terrain_level < LEVELS:
      raise ValueError(f"Terrain level must be between 0 and {LEVELS - 1}.")
    base.commands["parkour"].fixed_terrain_level = terrain_level
    terrain.terrain_generator = parkour_gap_terrain_cfg(seed=seed, fixed_level=terrain_level)
  if speed is not None:
    if not 0 <= speed <= torch.finfo(torch.float32).max:
      raise ValueError("Speed must be finite and nonnegative.")
    base.commands["parkour"].speed_range = (speed, speed)
  if nconmax is not None:
    base.sim.nconmax = nconmax
  base.observations["depth_image"] = ObservationGroupCfg(
    terms={"image": ObservationTermCfg(func=_depth_image)},
  )
  base.observations["depth_frame_info"] = ObservationGroupCfg(
    terms={"counters": ObservationTermCfg(func=_depth_frame_info)},
  )
  return DepthObservationEnvCfg(
    **{entry.name: getattr(base, entry.name) for entry in fields(base)},
    pb_depth=depth_cfg, depth_noise=depth_cfg.noise_profile == DEPTH_NOISE_PROFILE,
  )
