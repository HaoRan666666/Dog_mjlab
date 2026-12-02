"""Evaluate the visual Student on fixed Gap levels and held-out course seeds."""

import argparse
import json
from pathlib import Path

import torch

from src.parkour_student.checkpoint import checkpoint_depth_cfg, load_student
from src.parkour_student.environment import ParkourDepthEnv, student_env_cfg
from src.parkour_student.policy import StudentController
from src.tasks.extreme_parkour.gap.mdp import state
from src.terrains.extreme_parkour_gap import HORIZONTAL_SCALE, LEVELS, NUM_GAPS

LANDING_WINDOW_S = 0.2


def evaluate(args):
  model, payload = load_student(args.checkpoint_file, args.device)
  cfg = student_env_cfg(
    num_envs=args.num_envs, seed=args.seed, columns=args.columns, speed=args.speed,
    depth_cfg=checkpoint_depth_cfg(payload),
  )
  cfg.auto_reset = False
  cfg.curriculum["parkour"].params["update_levels"] = False
  env = ParkourDepthEnv(cfg, args.device)
  try:
    gap = state(env)
    window = round(LANDING_WINDOW_S / env.step_dt)
    rows = []
    for level in args.levels:
      gap.terrain.terrain_levels.fill_(level)
      gap.terrain.env_origins[:] = gap.terrain.terrain_origins[level, gap.terrain.terrain_types]
      policy = StudentController(model.eval(), use_estimator=args.use_estimator)
      obs, _ = env.reset()
      baseline = gap.episode_stats[level].clone()
      deadline = torch.full((env.num_envs, NUM_GAPS), -1, device=env.device, dtype=torch.long)
      stable = failed = censored = tick = 0
      episodes = 0
      with torch.no_grad():
        while episodes < args.episodes_per_level:
          tick += 1
          previous_crossings = gap.gaps_crossed.clone()
          actions = policy(obs)
          torch._assert_async(torch.isfinite(actions).all(), "Non-finite Student evaluation action.")
          obs, reward, terminated, timed_out, _ = env.step(actions)
          torch._assert_async(torch.isfinite(reward).all(), "Non-finite Student evaluation reward.")
          new_landings = (gap.gaps_crossed > previous_crossings).nonzero(as_tuple=True)[0]
          deadline[new_landings, previous_crossings[new_landings]] = tick + window
          pending = deadline >= 0
          unstable = pending & terminated[:, None]
          settled = pending & (deadline <= tick) & ~unstable
          early_exit = timed_out[:, None] & pending & ~(settled | unstable)
          stable += settled.sum().item()
          failed += unstable.sum().item()
          censored += early_exit.sum().item()
          deadline.masked_fill_(unstable | settled | early_exit, -1)
          done = (terminated | timed_out).nonzero(as_tuple=True)[0]
          if done.numel():
            obs, _ = env.reset(env_ids=done)
            episodes += done.numel()

      censored += (deadline >= 0).sum().item()
      counted, crossed, finish, *passed = (gap.episode_stats[level] - baseline).tolist()
      if counted != episodes:
        raise RuntimeError(f"Level {level} reported {counted} courses for {episodes} completed episodes.")
      nominal_width = 0.1 + 0.7 * level / (LEVELS - 1)
      width_cells = round(nominal_width / HORIZONTAL_SCALE)
      rows.append({
        "level": level, "nominal_width_m": round(nominal_width, 5),
        "gap_slice_width_m": 2 * (width_cells // 2) * HORIZONTAL_SCALE,
        "episodes": episodes, "completed_six_gap_episodes": passed[-1],
        "six_gap_success_rate": passed[-1] / episodes, "mean_consecutive_gaps": crossed / episodes,
        "waypoint_completion_rate": finish / episodes,
        "at_least_n_gaps_rate": {n: passed[n - 1] / episodes for n in range(1, NUM_GAPS + 1)},
        "landing_stability_rate": stable / (stable + failed) if stable + failed else None,
        "stable_landings": stable, "failed_landings": failed, "censored_landings": censored,
      })
    return rows
  finally:
    env.close()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint-file", type=Path, required=True)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--num-envs", type=int, default=40)
  parser.add_argument("--columns", type=int, default=40)
  parser.add_argument("--levels", nargs="+", type=int, choices=range(LEVELS), default=list(range(LEVELS)))
  parser.add_argument("--episodes-per-level", type=int, default=40)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--speed", type=float)
  parser.add_argument("--use-estimator", action="store_true")
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  if min(args.num_envs, args.columns, args.episodes_per_level) < 1:
    parser.error("Environment, terrain and episode counts must be positive.")
  rows = evaluate(args)
  total_episodes = sum(row["episodes"] for row in rows)
  report = {
    "seed": args.seed, "yaw_source": "vision", "velocity_source": "estimator" if args.use_estimator else "simulator_truth",
    "landing_window_s": LANDING_WINDOW_S, "episode_count": total_episodes,
    "six_gap_success_rate": sum(row["completed_six_gap_episodes"] for row in rows) / total_episodes,
    "levels": rows,
  }
  output = json.dumps(report, indent=2, allow_nan=False)
  print(output)
  if args.output:
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
  main()
