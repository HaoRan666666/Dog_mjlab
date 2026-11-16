"""Script to play RL agent with RSL-RL."""

import os
import json
import sys
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields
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
from src.perception import make_env


@dataclass(frozen=True)
class PlayConfig:
  agent: Literal["zero", "random", "trained"] = "trained"
  checkpoint_file: str | None = None
  export: bool = True
  """Export the loaded policy as ONNX and TorchScript before playback."""
  num_envs: int | None = None
  device: str | None = None
  video: bool = False
  video_length: int = 200
  video_height: int | None = None
  video_width: int | None = None
  camera: int | str | None = None
  viewer: Literal["auto", "native", "viser"] = "auto"
  show_depth_rays: bool = False
  """Show the depth camera's actual rays and crop in third-person Viser view."""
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


def run_play(task_id: str, cfg: PlayConfig):
  from src.playback.gamepad import LinuxGamepad

  controller = (
    LinuxGamepad(cfg.gamepad_device, cfg.gamepad_deadzone,
                 cfg.gamepad_axes, cfg.gamepad_signs)
    if cfg.gamepad else nullcontext()
  )
  with controller as gamepad:
    _run_play(task_id, cfg, gamepad)


def _run_play(task_id: str, cfg: PlayConfig, gamepad):
  configure_torch_backends()

  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)

  if cfg.show_depth_rays:
    from src.perception.depth_observation import DepthObservationEnvCfg
    if not isinstance(env_cfg, DepthObservationEnvCfg):
      raise ValueError("--show-depth-rays requires a depth task such as Unitree-Go2-Stairs-Depth")
    if cfg.viewer == "native":
      raise ValueError("--show-depth-rays requires --viewer viser (or auto)")

  if gamepad is not None:
    from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
    from src.playback.gamepad_command import GamepadVelocityCommandCfg

    twist = env_cfg.commands.get("twist")
    if not isinstance(twist, UniformVelocityCommandCfg):
      raise ValueError("Gamepad playback requires a uniform 'twist' velocity command.")
    if cfg.num_envs not in (None, 1):
      raise ValueError("Gamepad playback requires --num-envs 1.")
    if cfg.gamepad_speed_scale <= 0:
      raise ValueError("Gamepad speed scale must be greater than zero.")
    env_cfg.scene.num_envs = 1
    env_cfg.commands["twist"] = GamepadVelocityCommandCfg(
      **{field.name: getattr(twist, field.name) for field in fields(twist)},
      gamepad=gamepad,
      speed_scale=cfg.gamepad_speed_scale,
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
    log_root_path = (Path("logs") / "rsl_rl" / agent_cfg.experiment_name).resolve()
    if cfg.checkpoint_file is not None:
      resume_path = Path(cfg.checkpoint_file)
      if not resume_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {resume_path}")
      print(f"[INFO]: Loading checkpoint: {resume_path.name}")
    else:
      raise ValueError("Trained playback requires --checkpoint-file /path/to/model.pt")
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
      export_dir = log_dir / "exported"
      runner.export_policy_to_jit(str(export_dir), filename="policy.pt")
      runner.export_policy_to_onnx(str(export_dir), filename="policy.onnx")
      metadata = get_base_metadata(env.unwrapped, log_dir.name)
      from src.perception.depth_observation import DepthObservationEnvCfg
      if isinstance(env.unwrapped.cfg, DepthObservationEnvCfg):
        metadata.update({
          "observation_names": ["obs", "depth_image"],
          "obs_input": "float32 [N,135]; original stairs actor observation order",
          "depth_input": "float32 [N,8,18,32] normalized [0,1]; uint8 /255 before exported graph",
          "depth_encoder": "shared CNN per frame; concatenate oldest to newest; no GRU",
          "depth_config": json.dumps(asdict(env.unwrapped.cfg.pb_depth)),
        })
        (export_dir / "depth_contract.json").write_text(json.dumps(metadata, indent=2)+"\n")
      attach_metadata_to_onnx(str(export_dir / "policy.onnx"), metadata)
      print(f"[INFO]: Exported TorchScript and ONNX policies to: {export_dir}")

  # Handle "auto" viewer selection.
  if cfg.viewer == "auto":
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    resolved_viewer = "native" if has_display and not cfg.show_depth_rays else "viser"
    del has_display
  else:
    resolved_viewer = cfg.viewer

  if resolved_viewer == "native":
    NativeMujocoViewer(env, policy).run()
  elif resolved_viewer == "viser":
    if cfg.show_depth_rays:
      from src.playback.depth_scan import DepthScanViserViewer
      DepthScanViserViewer(env, policy).run()
    else:
      ViserPlayViewer(env, policy).run()
  else:
    raise RuntimeError(f"Unsupported viewer backend: {resolved_viewer}")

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
