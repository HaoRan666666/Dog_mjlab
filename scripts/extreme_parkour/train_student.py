"""Distill a visual Student from a trained Extreme Parkour Teacher."""

import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch

from src.parkour_student.checkpoint import checkpoint_depth_cfg, load_student, load_teacher, save_student
from src.parkour_student.environment import DEFAULT_DEPTH_CFG, NOISY_DEPTH_CFG, ParkourDepthEnv, student_env_cfg
from src.parkour_student.policy import ParkourStudent
from src.parkour_student.training import DistillationConfig, Distiller


def main(*, stones: bool = False):
  defaults = DistillationConfig()
  terrain_name = "Stones" if stones else "Gap"
  parser = argparse.ArgumentParser(description=f"Distill a visual Student from a trained Extreme Parkour {terrain_name} Teacher.")
  parser.add_argument("--teacher-checkpoint", required=True, type=Path)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--num-envs", type=int, default=defaults.num_envs)
  parser.add_argument("--steps-per-env", type=int, default=defaults.steps_per_env)
  parser.add_argument("--columns", type=int, default=1 if stones else defaults.columns)
  parser.add_argument("--seed", type=int, default=defaults.seed)
  parser.add_argument("--nconmax", type=int)
  parser.add_argument("--iterations", type=int, default=5000, help="Total target iteration, including a resumed run.")
  parser.add_argument("--save-interval", type=int, default=100)
  parser.add_argument("--log-dir", type=Path)
  parser.add_argument("--resume", type=Path)
  parser.add_argument("--depth-noise", action=argparse.BooleanOptionalAction,
                      help="Apply simulated depth noise. Resume inherits the checkpoint setting.")
  args = parser.parse_args()
  if min(args.num_envs, args.steps_per_env, args.columns, args.iterations, args.save_interval) < 1:
    parser.error("Environment, rollout, iteration and save counts must be positive.")

  cfg = DistillationConfig(args.num_envs, args.steps_per_env, args.columns, args.seed, args.nconmax)
  torch.manual_seed(cfg.seed)
  teacher, teacher_hash = load_teacher(args.teacher_checkpoint, args.device, stones=stones)
  if args.resume:
    student, payload = load_student(args.resume, args.device, stones=stones)
    if payload["teacher_sha256"] != teacher_hash or payload["training"] != asdict(cfg):
      parser.error("Resume requires the original Teacher and distillation configuration.")
    if args.iterations <= payload["iteration"]:
      parser.error("Target iteration must be greater than the checkpoint iteration.")
    depth_cfg = checkpoint_depth_cfg(payload)
    if args.depth_noise is not None and args.depth_noise != (depth_cfg == NOISY_DEPTH_CFG):
      parser.error("Resume requires the checkpoint's depth noise setting.")
  else:
    student, payload = ParkourStudent.from_teacher(teacher), None
    depth_cfg = NOISY_DEPTH_CFG if args.depth_noise else DEFAULT_DEPTH_CFG

  terrain = "stones" if stones else "gap"
  log_root = Path("logs/rsl_rl") / f"go2_extreme_parkour_{terrain}_student"
  log_dir = args.log_dir or log_root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  log_dir.mkdir(parents=True, exist_ok=False)
  env_cfg = student_env_cfg(
    stones=stones, num_envs=cfg.num_envs, seed=cfg.seed, columns=cfg.columns, nconmax=cfg.nconmax,
    depth_cfg=depth_cfg,
  )
  print(f"Depth noise: {depth_cfg.noise_profile}", flush=True)
  env = ParkourDepthEnv(env_cfg, args.device)
  try:
    distiller = Distiller(env, teacher, student, cfg)
    start_iteration = distiller.restore(payload, teacher_hash) if payload else 0
    with (log_dir / "metrics.jsonl").open("w", encoding="utf-8") as stream:
      for iteration in range(start_iteration + 1, args.iterations + 1):
        metrics = distiller.update()
        line = json.dumps({"iteration": iteration, **metrics}, allow_nan=False)
        peak = metrics["peak_torch_cuda_allocated_mib"]
        cuda_peak = f"  |  PyTorch CUDA peak {peak:.0f} MiB" if peak is not None else ""
        print(
          f"\nIteration {iteration}/{args.iterations}\n"
          f"  Action loss {metrics['action_loss']:.4f}  |  Yaw loss {metrics['yaw_loss']:.4f}\n"
          f"  Yaw gate true {metrics['yaw_gate_true_ratio']:.1%}  |  Depth labels {metrics['depth_labels']}\n"
          f"  {metrics['fps']:.0f} env steps/s{cuda_peak}",
          flush=True,
        )
        stream.write(line + "\n")
        stream.flush()
        if iteration % args.save_interval == 0 or iteration == args.iterations:
          path = log_dir / f"model_{iteration}.pt"
          save_student(path, student, distiller.optimizer, asdict(cfg), iteration, teacher_hash, depth_cfg=env_cfg.pb_depth, stones=stones)
          print(f"Saved {path}", flush=True)
  finally:
    env.close()
