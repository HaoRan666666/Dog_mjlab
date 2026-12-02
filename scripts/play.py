"""Script to play RL agent with RSL-RL."""

import os
import json
import sys
import math
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Literal

import torch
import tyro

from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer
from src.model_paths import PRETRAINED, require_checkpoint
from src.perception import make_env


@dataclass(frozen=True)
class PlayConfig:
  agent: Literal["zero", "random", "trained"] = "trained"
  checkpoint_file: str | None = None
  export: bool = True
  """Export the loaded policy as ONNX and TorchScript before playback."""
  num_envs: int | None = None
  device: str | None = None
  speed: float | None = None
  """Fixed forward speed command in m/s for the Gap or Stones Teacher."""
  terrain_level: int | None = None
  """Fixed playback terrain level (Stones Teacher 0–4, Gap Teacher 0–9)."""
  stair_height: float | None = None
  """Riser height in metres for a single uphill Stairs or Stairs-Depth tile."""
  video: bool = False
  video_length: int = 200
  video_height: int | None = None
  video_width: int | None = None
  camera: int | str | None = None
  viewer: Literal["auto", "native", "viser"] = "auto"
  show_depth_rays: bool = False
  """Show the depth camera's actual rays and crop in third-person Viser view."""
  show_depth_images: bool = False
  """Show full depth, processed crop and Actor history images in Viser."""
  depth_noise: bool = True
  """Apply configured depth image noise when a depth camera is present."""
  no_terminations: bool = False
  """Disable all termination conditions when previewing a policy."""
  gamepad: bool = False
  """Control velocity with a local Linux Xbox-style gamepad."""
  gamepad_device: str = "/dev/input/js0"
  gamepad_deadzone: float = 0.12
  gamepad_speed_scale: float = 1.0
  """Scale all gamepad velocity commands after mapping the stick ranges."""
  gamepad_axes: tuple[int, int, int] | None = None
  """Optional joystick axis indices for vx, vy, yaw (default: auto-detect)."""
  gamepad_signs: tuple[int, int, int] = (-1, -1, -1)
  keyboard: bool = False
  """Control velocity from a focused local keyboard window (WASD, Q/E, Space)."""
  keyboard_speed_scale: float = 0.5
  """Fraction of task velocity limits when holding a key."""


def run_play(task_id: str, cfg: PlayConfig):
  from src.playback.gamepad import LinuxGamepad
  from src.playback.keyboard import KeyboardController

  if cfg.gamepad and cfg.keyboard:
    raise ValueError("Choose either --gamepad or --keyboard.")
  if cfg.gamepad or cfg.keyboard:
    if cfg.num_envs not in (None, 1):
      raise ValueError("Manual playback requires --num-envs 1.")
    scale = cfg.keyboard_speed_scale if cfg.keyboard else cfg.gamepad_speed_scale
    if not math.isfinite(scale) or scale <= 0:
      raise ValueError("Control speed scale must be finite and greater than zero.")
  if cfg.keyboard:
    controller = KeyboardController()
  elif cfg.gamepad:
    controller = LinuxGamepad(cfg.gamepad_device, cfg.gamepad_deadzone,
                             cfg.gamepad_axes, cfg.gamepad_signs)
  else:
    controller = nullcontext()
  with controller as control:
    _run_play(task_id, cfg, control)


def _run_play(task_id: str, cfg: PlayConfig, controller):
  configure_torch_backends()

  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  env_cfg = load_env_cfg(task_id, play=True)
  if cfg.stair_height is not None:
    if task_id not in {"Unitree-Go2-Stairs", "Unitree-Go2-Stairs-Depth"}:
      raise ValueError("--stair-height is supported by Stairs and Stairs-Depth playback.")
    from src.terrains.stairs import fixed_height_stairs_terrain_cfg

    terrain = env_cfg.scene.terrain
    assert terrain is not None
    terrain.terrain_generator = fixed_height_stairs_terrain_cfg(cfg.stair_height, env_cfg.seed)
    env_cfg.events.pop("randomize_terrain", None)
    env_cfg.events["reset_base"].params["pose_range"] = {}

  if cfg.speed is not None or cfg.terrain_level is not None:
    from src.tasks.extreme_parkour.gap.mdp import GapCommandCfg
    from src.tasks.extreme_parkour.stones.mdp import StonesCommandCfg

    parkour_command = env_cfg.commands.get("parkour")
    if cfg.speed is not None:
      if not isinstance(parkour_command, (GapCommandCfg, StonesCommandCfg)):
        raise ValueError("--speed is supported by Gap and Stones Teacher playback.")
      if not 0.0 <= cfg.speed <= torch.finfo(torch.float32).max:
        raise ValueError("--speed must be a finite nonnegative speed in m/s.")
      parkour_command.speed_range = (cfg.speed, cfg.speed)
    if cfg.terrain_level is not None:
      level = cfg.terrain_level
      terrain = env_cfg.scene.terrain
      if isinstance(parkour_command, StonesCommandCfg):
        from src.terrains.extreme_parkour_stones import training_curriculum

        if not 0 <= level < len(training_curriculum):
          raise ValueError(f"Stones --terrain-level must be between 0 and {len(training_curriculum) - 1}.")
        assert terrain is not None and terrain.terrain_generator is not None
        for tile in terrain.terrain_generator.sub_terrains.values():
          tile.layouts = (training_curriculum[level],)
      elif isinstance(parkour_command, GapCommandCfg):
        from src.terrains.extreme_parkour_gap import LEVELS, parkour_gap_terrain_cfg

        if not 0 <= level < LEVELS:
          raise ValueError(f"--terrain-level must be between 0 and {LEVELS - 1}.")
        parkour_command.fixed_terrain_level = level
        assert terrain is not None and terrain.terrain_generator is not None
        terrain.terrain_generator = parkour_gap_terrain_cfg(
          seed=terrain.terrain_generator.seed, fixed_level=level,
        )
      else:
        raise ValueError("--terrain-level is supported by Gap and Stones Teacher playback.")

  agent_cfg = load_rl_cfg(task_id)
  policy_uses_depth = "depth_image" in agent_cfg.obs_groups.get("actor", ())
  from src.perception.depth_observation import DepthObservationEnvCfg

  show_depth = cfg.show_depth_rays or cfg.show_depth_images
  if show_depth:
    if not isinstance(env_cfg, DepthObservationEnvCfg):
      if task_id not in {"Unitree-Go2-Flat", "Unitree-Go2-Rough", "Unitree-Go2-Stairs"}:
        raise ValueError("Depth visualization requires a Go2 task")
      from src.tasks.velocity.config.go2.stairs_depth import with_go2_depth_camera
      env_cfg = with_go2_depth_camera(env_cfg)
      print("[INFO]: Depth camera enabled for viewing only; policy inputs are unchanged.")
    if cfg.viewer == "native":
      raise ValueError("Depth visualization requires --viewer viser (or auto)")

  if isinstance(env_cfg, DepthObservationEnvCfg):
    env_cfg = replace(env_cfg, depth_noise=cfg.depth_noise)

  if controller is not None:
    from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
    from src.playback.manual_command import ManualVelocityCommandCfg

    twist = env_cfg.commands.get("twist")
    if not isinstance(twist, UniformVelocityCommandCfg):
      raise ValueError("Manual playback requires a uniform 'twist' velocity command.")
    env_cfg.scene.num_envs = 1
    env_cfg.commands["twist"] = ManualVelocityCommandCfg(
      **{field.name: getattr(twist, field.name) for field in fields(twist)},
      controller=controller,
      speed_scale=cfg.keyboard_speed_scale if cfg.keyboard else cfg.gamepad_speed_scale,
    )

  DUMMY_MODE = cfg.agent in {"zero", "random"}
  TRAINED_MODE = not DUMMY_MODE

  # Disable terminations if requested.
  if cfg.no_terminations:
    env_cfg.terminations = {}
    print("[INFO]: Terminations disabled")

  log_dir: Path | None = None
  resume_path: Path | None = None
  if TRAINED_MODE:
    if cfg.checkpoint_file is not None:
      resume_path = require_checkpoint(Path(cfg.checkpoint_file))
      print(f"[INFO]: Loading checkpoint: {resume_path.name}")
    else:
      raise ValueError(
        "Trained playback requires --checkpoint-file /path/to/model.pt. "
        "List archives with python scripts/models/download.py --list."
      )
    log_dir = resume_path.parent

  if cfg.num_envs is not None:
    env_cfg.scene.num_envs = cfg.num_envs
  if cfg.video_height is not None:
    env_cfg.viewer.height = cfg.video_height
  if cfg.video_width is not None:
    env_cfg.viewer.width = cfg.video_width

  render_mode = "rgb_array" if (TRAINED_MODE and cfg.video) else None
  if cfg.video and DUMMY_MODE:
    print(
      "[WARN] Video recording with dummy agents is disabled (no checkpoint/log_dir)."
    )
  env = make_env(cfg=env_cfg, device=device, render_mode=render_mode)

  if TRAINED_MODE and cfg.video:
    print("[INFO] Recording videos during play")
    assert log_dir is not None  # log_dir is set in TRAINED_MODE block
    env = VideoRecorder(
      env,
      video_folder=log_dir / "videos" / "play",
      step_trigger=lambda step: step == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )

  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  if DUMMY_MODE:
    action_shape: tuple[int, ...] = env.unwrapped.action_space.shape
    if cfg.agent == "zero":

      class PolicyZero:
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return torch.zeros(action_shape, device=env.unwrapped.device)

      policy = PolicyZero()
    else:

      class PolicyRandom:
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return 2 * torch.rand(action_shape, device=env.unwrapped.device) - 1

      policy = PolicyRandom()
  else:
    runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(
      str(resume_path), load_cfg={"actor": True}, strict=True, map_location=device
    )
    policy = runner.get_inference_policy(device=device)
    if cfg.export:
      assert log_dir is not None
      archive = log_dir.resolve()
      if archive.is_relative_to(PRETRAINED):
        export_dir = Path("logs") / "exports" / archive.relative_to(PRETRAINED)
      else:
        export_dir = log_dir / "exported"
      runner.export_policy_to_jit(str(export_dir), filename="policy.pt")
      runner.export_policy_to_onnx(str(export_dir), filename="policy.onnx")
      policy_metadata = getattr(runner, "get_policy_export_metadata", None)
      metadata = (
        policy_metadata(log_dir.name)
        if policy_metadata is not None
        else get_base_metadata(env.unwrapped, log_dir.name)
      )
      from src.perception.depth_observation import DepthObservationEnvCfg
      if policy_uses_depth and isinstance(env.unwrapped.cfg, DepthObservationEnvCfg):
        depth_cfg = env.unwrapped.cfg.pb_depth
        frames, height, width = depth_cfg.observation_shape
        metadata.update({
          "observation_names": ["obs", "depth_image"],
          "obs_input": "float32 [N,135]; original stairs actor observation order",
          "depth_input": f"float32 [N,{frames},{height},{width}] normalized [0,1]; uint8 /255 before exported graph",
          "depth_encoder": "shared CNN per frame; GRU oldest to newest; final 256-D hidden state; zero initial state per stack",
          "depth_config": json.dumps(asdict(depth_cfg)),
          "depth_noise_enabled": str(env.unwrapped.cfg.depth_noise).lower(),
        })
        (export_dir / "depth_contract.json").write_text(json.dumps(metadata, indent=2)+"\n")
      attach_metadata_to_onnx(str(export_dir / "policy.onnx"), metadata)
      print(f"[INFO]: Exported TorchScript and ONNX policies to: {export_dir}")

  # Handle "auto" viewer selection.
  if cfg.viewer == "auto":
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    resolved_viewer = "native" if has_display and not show_depth else "viser"
    del has_display
  else:
    resolved_viewer = cfg.viewer

  viewer_kwargs = {}
  if resolved_viewer == "native":
    viewer_cls = NativeMujocoViewer
  elif resolved_viewer == "viser":
    if show_depth:
      from src.playback.depth_images import DepthViserViewer
      viewer_cls = DepthViserViewer
      if cfg.show_depth_rays:
        from src.playback.depth_scan import DepthScanViserViewer
        viewer_cls = DepthScanViserViewer
      viewer_kwargs.update(
        show_depth_images=cfg.show_depth_images, policy_uses_depth=policy_uses_depth,
      )
    else:
      viewer_cls = ViserPlayViewer
  else:
    raise RuntimeError(f"Unsupported viewer backend: {resolved_viewer}")

  if cfg.keyboard:
    from src.playback.keyboard import keyboard_viewer_class
    viewer_cls = keyboard_viewer_class(viewer_cls)
    viewer_kwargs["keyboard"] = controller
  try:
    viewer_cls(env, policy, **viewer_kwargs).run()
  finally:
    env.close()


def main():
  # Parse first argument to choose the task.
  # Import tasks to populate the registry.
  import mjlab.tasks  # noqa: F401
  import src.tasks

  all_tasks = [task for task in list_tasks() if task.startswith("Unitree-")]
  chosen_task = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    args=sys.argv[1:2],
    add_help=True,
  )
  remaining_args = sys.argv[2:]

  # Parse the rest of the arguments + allow overriding env_cfg and agent_cfg.
  agent_cfg = load_rl_cfg(chosen_task)

  args = tyro.cli(
    PlayConfig,
    args=remaining_args,
    default=PlayConfig(),
    prog=sys.argv[0] + f" {chosen_task}",
  )
  del remaining_args, agent_cfg

  run_play(chosen_task, args)


if __name__ == "__main__":
  main()
