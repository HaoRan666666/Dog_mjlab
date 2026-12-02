"""Evaluate the scandot teacher on a fixed set of levels and unseen courses."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from src.model_paths import require_checkpoint
from src.tasks.extreme_parkour.gap.config import gap_teacher_env_cfg, gap_teacher_runner_cfg
from src.tasks.extreme_parkour.gap.mdp import state
from src.tasks.extreme_parkour.rl import ParkourRunner
from src.terrains.extreme_parkour_gap import HORIZONTAL_SCALE, LEVELS, NUM_GAPS


def evaluate(args: argparse.Namespace) -> list[dict]:
  checkpoint = require_checkpoint(args.checkpoint_file) if args.checkpoint_file else None
  cfg = gap_teacher_env_cfg(columns=args.columns)
  cfg.seed = args.seed
  cfg.scene.num_envs = args.num_envs
  assert cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None
  cfg.scene.terrain.terrain_generator.seed = args.seed
  cfg.curriculum["parkour"].params["update_levels"] = False
  env = ManagerBasedRlEnv(cfg, device=args.device)
  try:
    wrapper = RslRlVecEnvWrapper(env)
    gap = state(env)
    if checkpoint:
      runner = ParkourRunner(wrapper, asdict(gap_teacher_runner_cfg()), device=args.device)
      runner.load(str(checkpoint), load_cfg={"actor": True}, map_location=args.device)
      policy = runner.get_inference_policy(device=args.device)
    else:
      def policy(obs):
        return torch.zeros((wrapper.num_envs, wrapper.num_actions), device=wrapper.device)

    rows = []
    for level in args.levels:
      terrain = gap.terrain
      terrain.terrain_levels.fill_(level)
      terrain.env_origins[:] = terrain.terrain_origins[level, terrain.terrain_types]
      obs, _ = wrapper.reset()
      baseline = gap.episode_stats[level].clone()
      with torch.no_grad():
        while (gap.episode_stats[level, 0] - baseline[0]).item() < args.episodes_per_level:
          obs, rewards, _, _ = wrapper.step(policy(obs))
          torch._assert_async(torch.isfinite(obs["teacher"]).all(), "Non-finite eval observation")
          torch._assert_async(torch.isfinite(rewards).all(), "Non-finite eval reward")
      episodes, crossed, finish, *passed = (gap.episode_stats[level] - baseline).tolist()
      width_cells = round((0.1 + 0.7 * level / (LEVELS - 1)) / HORIZONTAL_SCALE)
      rows.append({
        "level": level, "nominal_width_m": round(0.1 + 0.7 * level / (LEVELS - 1), 5),
        "gap_slice_width_m": 2 * (width_cells // 2) * HORIZONTAL_SCALE,
        "episodes": episodes, "six_gap_success_rate": passed[-1] / episodes,
        "mean_consecutive_gaps": crossed / episodes, "official_finish_rate": finish / episodes,
        "at_least_n_gaps_rate": {n: passed[n - 1] / episodes for n in range(1, NUM_GAPS + 1)},
      })
    return rows
  finally:
    env.close()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  policy_group = parser.add_mutually_exclusive_group(required=True)
  policy_group.add_argument("--checkpoint-file", type=Path)
  policy_group.add_argument("--zero-policy", action="store_true", help="Exercise the evaluator without a checkpoint.")
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--num-envs", type=int, default=40)
  parser.add_argument("--columns", type=int, default=40)
  parser.add_argument("--levels", nargs="+", type=int, choices=range(LEVELS), default=list(range(LEVELS)))
  parser.add_argument("--episodes-per-level", type=int, default=40, help="Minimum completed episodes per level.")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  if min(args.num_envs, args.columns, args.episodes_per_level) < 1:
    parser.error("--num-envs, --columns and --episodes-per-level must be positive")
  results = evaluate(args)
  report = json.dumps({"seed": args.seed, "levels": results}, indent=2)
  print(report)
  if args.output:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
  main()
