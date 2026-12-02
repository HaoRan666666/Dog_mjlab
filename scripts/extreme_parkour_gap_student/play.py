"""Play a Gap Student with visual yaw and persistent per-environment GRU state."""

import argparse
from pathlib import Path

import torch
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.viewer import NativeMujocoViewer

from src.parkour_student.checkpoint import checkpoint_depth_cfg, load_student
from src.parkour_student.environment import CAMERA_INTERVAL, ParkourDepthEnv, student_env_cfg
from src.parkour_student.policy import StudentController
from src.playback.depth_images import DepthViserViewer
from src.playback.depth_scan import DepthScanViserViewer
from src.terrains.extreme_parkour_gap import LEVELS
from src.terrains.extreme_parkour_stones import training_curriculum


def main(*, stones: bool = False):
  parser = argparse.ArgumentParser(description=__doc__.replace("Gap", "Stones") if stones else __doc__)
  parser.add_argument("--checkpoint-file", type=Path, required=True)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--viewer", choices=("viser", "native", "headless"), default="viser")
  parser.add_argument("--show-depth-images", action="store_true", help="Show camera and policy depth images in Viser.")
  parser.add_argument("--show-depth-rays", action="store_true", help="Draw the camera's sampled rays in Viser.")
  parser.add_argument("--terrain-level", type=int, choices=range(len(training_curriculum) if stones else LEVELS))
  parser.add_argument("--speed", type=float)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--use-estimator", action="store_true", help="Use the copied estimator instead of true velocity.")
  parser.add_argument("--steps", type=int, help="Limit headless playback steps (default 200).")
  args = parser.parse_args()
  if args.steps is not None and (args.steps < 1 or args.viewer != "headless"):
    parser.error("--steps requires headless playback and a positive count.")
  if (args.show_depth_images or args.show_depth_rays) and args.viewer != "viser":
    parser.error("--show-depth-images and --show-depth-rays require --viewer viser.")

  model, payload = load_student(args.checkpoint_file, args.device, stones=stones)
  policy = StudentController(model.eval(), use_estimator=args.use_estimator)
  cfg = student_env_cfg(
    stones=stones, num_envs=1, seed=args.seed, play=True, terrain_level=args.terrain_level, speed=args.speed,
    depth_cfg=checkpoint_depth_cfg(payload),
  )
  env = ParkourDepthEnv(cfg, args.device)
  print(f"Yaw source: vision. Velocity source: {'copied estimator' if args.use_estimator else 'simulated truth'}.")
  try:
    if args.viewer == "headless":
      with torch.no_grad():
        count = args.steps or 200
        obs, _ = env.reset()
        for _ in range(count):
          actions = policy(obs)
          torch._assert_async(torch.isfinite(actions).all(), "Non-finite Student play action.")
          obs, *_ = env.step(actions)
      print(f"Completed {count} Student play steps.")
    else:
      wrapper = RslRlVecEnvWrapper(env)
      if args.viewer == "viser":
        viewer = DepthScanViserViewer if args.show_depth_rays else DepthViserViewer
        viewer(
          wrapper, policy, show_depth_images=args.show_depth_images,
          normalized_depth_range=(-0.5, 0.5), depth_sample_interval=CAMERA_INTERVAL,
        ).run()
      else:
        NativeMujocoViewer(wrapper, policy).run()
  finally:
    env.close()


if __name__ == "__main__":
  main()
