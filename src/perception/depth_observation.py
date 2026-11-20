"""P-BFM camera lifecycle and depth observation; training stays in native RSL PPO."""

from dataclasses import dataclass, replace

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.utils.spaces import Box, batch_space

from .depth_camera import make_depth_camera_sensor_cfg
from .instinct_direct_depth import DirectDepthConfig, DirectDepthRuntime


@dataclass(kw_only=True)
class DepthObservationEnvCfg(ManagerBasedRlEnvCfg):
  pb_depth: DirectDepthConfig
  depth_noise: bool = True
  """Apply the configured image noise during training and playback."""
  zero_depth_input: bool = False
  """Feed zero images to the policy while continuing the camera pipeline."""


def depth_image(env):
  """Shape probe at manager construction; cached depth on subsequent calls."""
  if hasattr(env, "_depth_obs"):
    return env._depth_obs
  return torch.zeros(env.num_envs, *env.cfg.pb_depth.observation_shape,
                     dtype=torch.uint8, device=env.device)


class DepthObservationEnv(ManagerBasedRlEnv):
  def _configure_gym_env_spaces(self):
    super()._configure_gym_env_spaces()
    self.single_observation_space.spaces["depth_image"] = Box(
      shape=self.cfg.pb_depth.observation_shape, low=0, high=255, dtype="uint8")
    self.observation_space = batch_space(self.single_observation_space, self.num_envs)

  def __init__(self, cfg, device, **kwargs):
    c = cfg.pb_depth
    c.validate()
    camera = c.camera_config()
    sensor = make_depth_camera_sensor_cfg(
      camera, torso_body_name=c.mount_body, ray_origin_shift=c.min_distance,
      raycast_max_distance=c.raycast_max_distance, exclude_parent_body=c.exclude_parent_body,
      position_error=c.position_error, angle_error_rad=c.angle_error_rad,
      angle_error_rpy_rad=c.angle_error_rpy_rad, installation_frame=c.installation_frame,
      installation_position_parent_frame=c.installation_position_parent_frame,
    )
    cfg = replace(cfg, scene=replace(cfg.scene, sensors=(*(cfg.scene.sensors or ()), sensor)))
    super().__init__(cfg, device, **kwargs)
    self.depth_sensor = self.scene.sensors[camera.name]
    self.depth_runtime = DirectDepthRuntime(
      self.num_envs, self.device, c, enable_noise=cfg.depth_noise,
    )
    self.sim.forward()
    self.sim.sense()
    self._refresh_depth(reset_ids=torch.arange(self.num_envs, device=self.device))

  def _reset_idx(self, env_ids):
    super()._reset_idx(env_ids)
    self._depth_reset_ids = env_ids
    if hasattr(self, "depth_sensor") and hasattr(self.depth_sensor, "randomize_installation"):
      self.depth_sensor.randomize_installation(env_ids)

  def _refresh_depth(self, *, advance=False, reset_ids=None):
    if advance:
      self.depth_runtime.append_from_sensor(self.depth_sensor)
    if reset_ids is not None:
      self.depth_runtime.reset_from_sensor(
        self.depth_sensor, reset_ids, reuse_current_frame=advance,
      )
    # A later partial reset must never mutate an already returned rollout sample.
    history = self.depth_runtime.observation()
    self._depth_obs = torch.zeros_like(history) if self.cfg.zero_depth_input else history.clone()

  def reset(self, *, seed=None, env_ids=None, options=None):
    obs, extras = super().reset(seed=seed, env_ids=env_ids, options=options)
    ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
    self._refresh_depth(reset_ids=ids)
    obs["depth_image"] = self._depth_obs
    return obs, extras

  def step(self, action):
    self._depth_reset_ids = None
    result = super().step(action)
    self._refresh_depth(advance=True, reset_ids=self._depth_reset_ids)
    result[0]["depth_image"] = self._depth_obs
    return result
