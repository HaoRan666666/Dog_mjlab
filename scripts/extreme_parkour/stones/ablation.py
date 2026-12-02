"""Run the four Stones reward conditions sequentially and evaluate matched model_1000 checkpoints."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import numpy as np
import torch

from src.tasks.extreme_parkour.stones.config import TASK_ID
from scripts.train import TrainConfig, run_train
from scripts.extreme_parkour.stones.eval_teacher import evaluate

ROOT = Path("logs/rsl_rl/go2_extreme_parkour_stones_teacher")
BASE = ROOT / "2026-11-25_03-08-16_stones10_motion_fall"
OUTPUT = ROOT / "ablation_1000_20261125"
MARK = "model_1000.pt"


def wait_for_baseline(pid):
  checkpoint = BASE / MARK
  process = Path(f"/proc/{pid}")
  while True:
    if checkpoint.is_file():
      try:
        with zipfile.ZipFile(checkpoint) as archive:
          valid = archive.testzip() is None
        if valid and torch.load(checkpoint, map_location="cpu", weights_only=False)["iter"] == 1000:
          break
      except (OSError, EOFError, zipfile.BadZipFile):
        pass
    if not process.exists():
      raise RuntimeError("Baseline exited before a complete model_1000.pt was available")
    time.sleep(15)
  if process.exists():
    args = (process / "cmdline").read_bytes().split(b"\0")
    if (process / "cwd").resolve() != Path.cwd() or not set(
        [b"scripts/train.py", TASK_ID.encode(), b"stones10_motion_fall"]
    ).issubset(args) or not list(BASE.glob(f"events.*.{pid}.0")):
      raise RuntimeError("Baseline process identity mismatch")
    import signal
    os.kill(pid, signal.SIGTERM)
    for _ in range(60):
      if not process.exists():
        break
      time.sleep(1)
    else:
      raise RuntimeError("Baseline did not exit")


def train(group, seed, directory):
  if directory.exists():
    raise RuntimeError(f"Training directory already exists: {directory}")
  cfg = TrainConfig.from_task(TASK_ID)
  cfg.env.scene.num_envs = 6144
  cfg.env.sim.nan_guard.enabled = True
  cfg.agent.seed = seed
  cfg.agent.max_iterations = 1001  # RSL-RL starts checkpoint numbering at zero.
  cfg.agent.save_interval = 100
  cfg.agent.run_name = directory.name
  if group in ("A", "C"):
    cfg.env.rewards["parkour"].params["weights"]["route_progress"] = 0.5
  if group in ("C", "D"):
    cfg.env.rewards["parkour"].params["exponential_tracking"] = True
  run_train(TASK_ID, cfg, directory)


def evaluate_run(checkpoint, directory):
  directory.mkdir(parents=True, exist_ok=True)
  for level in range(5):
    for layout_seed in (101, 102, 103):
      path = directory / f"L{level}_layout{layout_seed}.json"
      if path.exists():
        continue
      result = evaluate(checkpoint, seed=layout_seed, device="cuda:0", num_envs=16,
                        episodes=16, speed=0.5, terrain_level=level)
      temp = path.with_suffix(".tmp")
      temp.write_text(json.dumps(result, indent=2))
      temp.replace(path)
  summary = {}
  for level in range(5):
    rows = [row for path in directory.glob(f"L{level}_layout*.json")
            for row in json.loads(path.read_text())["outcomes"]]
    traversing = [r["median_projected_mps"] for r in rows if r["obstacle_samples"]]
    entered = [r for r in rows if r["platform_entry_projected_mps"] is not None]
    samples = sum(r["obstacle_samples"] for r in rows)
    summary[f"L{level}"] = {
      "episodes": len(rows), "entered_obstacle_episodes": len(traversing),
      "median_episode_obstacle_speed": float(np.median(traversing)) if traversing else None,
      "overspeed_fraction": sum(r["steps_above_0_75_mps"] for r in rows) / samples if samples else None,
      "mean_stones": np.mean([len(r["visited_ids"]) for r in rows]),
      "success_rate": np.mean([r["success"] for r in rows]),
      "platform_reach_rate": len(entered) / len(rows),
      "mean_platform_entry_speed": np.mean([r["platform_entry_projected_mps"] for r in entered]) if entered else None,
      "fall_rate_after_entry": np.mean([r["fell_or_left"] for r in entered]) if entered else None,
    }
  (directory / "summary.json").write_text(json.dumps(summary, indent=2))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("action", choices=["queue", "train", "eval"])
  parser.add_argument("--group", default="A", choices=list("ABCD"))
  parser.add_argument("--seed", type=int, default=1)
  parser.add_argument("--baseline-pid", type=int)
  args = parser.parse_args()
  directory = BASE if (args.group, args.seed) == ("A", 1) else OUTPUT / f"{args.group}_seed{args.seed}"
  if args.action == "train":
    train(args.group, args.seed, directory)
  elif args.action == "eval":
    evaluate_run(directory / MARK, OUTPUT / "evaluations" / f"{args.group}_seed{args.seed}")
  else:
    if args.baseline_pid is None:
      parser.error("queue requires --baseline-pid")
    wait_for_baseline(args.baseline_pid)
    for seed in (1, 2, 3):
      for group in "ABCD":
        options = ["--seed", str(seed), "--group", group]
        directory = BASE if (group, seed) == ("A", 1) else OUTPUT / f"{group}_seed{seed}"
        for action in ("train", "eval"):
          if action == "train" and (directory / MARK).exists():
            continue
          print(f"{action} {group} seed={seed}", flush=True)
          subprocess.run([sys.executable, __file__, action, *options], check=True)


if __name__ == "__main__":
  main()
