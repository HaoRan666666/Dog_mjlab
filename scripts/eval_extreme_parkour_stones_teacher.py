"""Evaluate a Stones checkpoint or inspect the fixed course and its Scandots."""

from __future__ import annotations

import argparse
import csv
import json
from copy import copy
from dataclasses import asdict, replace
from math import copysign, cos, radians, sin
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from src.tasks.extreme_parkour.mdp import PROPRIO, SCAN
from src.tasks.extreme_parkour.rl import ParkourRunner
from src.tasks.extreme_parkour.stones.config import stones_teacher_env_cfg, stones_teacher_runner_cfg
from src.tasks.extreme_parkour.stones.mdp import RECTANGLE_TOLERANCE, state
from src.terrains.extreme_parkour_stones import (
  NUM_STONES, course_supports, original_target, training_curriculum,
)

ROW_COLORS = ("#bd772e", "#507cb4")
PLATFORM_COLOR = "#518c8f"
DARK = "#253744"


def _plot_course(ax, layout, supports, *, side: bool = False) -> None:
  from matplotlib.patches import Rectangle

  top, floor = layout.support_top_z, layout.void_floor_z
  for support in supports:
    x0, x1, y0, y1 = support.bounds
    platform = support.id in (0, NUM_STONES + 1)
    color = PLATFORM_COLOR if platform else ROW_COLORS[int(support.center[1] < 0)]
    bottom, height = (floor, top - floor) if side else (y0, y1 - y0)
    ax.add_patch(Rectangle((x0, bottom), x1 - x0, height, facecolor=color, alpha=0.78))
    label = "Start" if support.id == 0 else "Finish" if platform else str(support.id)
    label_y = (floor + top) / 2 if side else support.center[1]
    ax.text(support.center[0], label_y, label,
            ha="center", va="center", color="white", fontsize=8)
  ax.set_xlim(-0.075, layout.length + 0.075)
  ax.set_xlabel("Course X (m)")
  if side:
    ax.axhline(floor, color=DARK, lw=1)
    ax.set_ylim(floor - 0.08, top + 0.12)
    ax.set_ylabel("Z (m)")
  else:
    ax.set_ylim(-layout.width / 2 - 0.08, layout.width / 2 + 0.08)
    ax.set_ylabel("Y (m)")
  ax.set_aspect("equal", adjustable="box")
  ax.grid(alpha=0.18)


def _write_geometry_plot(directory: Path, supports) -> None:
  import matplotlib.pyplot as plt

  fig, (top, side) = plt.subplots(2, 1, figsize=(10, 5.5), layout="constrained")
  _plot_course(top, original_target, supports)
  top.set_title("Top view · seeded target layout")
  _plot_course(side, original_target, supports, side=True)
  rise_mm = (original_target.support_top_z - original_target.void_floor_z) * 1000
  side.set_title(f"Side projection · {rise_mm:g} mm from floor to top")
  fig.savefig(directory / "stones_geometry.png", dpi=160)
  plt.close(fig)


def _write_scan_plot(directory: Path, cases: list[dict], supports) -> None:
  import matplotlib.pyplot as plt
  from matplotlib.lines import Line2D

  rows = (len(cases) + 1) // 2
  fig, axes = plt.subplots(rows, 2, figsize=(12, 2.5 * rows), layout="constrained")
  for ax, case in zip(axes.flat, cases):
    _plot_course(ax, original_target, supports)
    samples = np.asarray(case["samples"])
    hits = samples[:, 3] >= 0
    colors = np.where(hits, "#177047", "#913751")
    ax.scatter(samples[:, 0], samples[:, 1], c=colors, s=9, zorder=3)
    ax.scatter(*case["root"][:2], marker="x", c=DARK, s=35, zorder=4)
    ax.set_xlim(-0.3, original_target.length + 0.9)
    ax.set_ylim(-1.15, 1.15)
    counts = " / ".join(str(count) for count in case["stone_counts"])
    ax.set_title(f'{case["name"]} · stones 1–{NUM_STONES}: {counts}', fontsize=10)
  for ax in axes.flat[len(cases):]:
    ax.set_visible(False)
  fig.legend(handles=[
    Line2D([], [], marker="o", ls="", color="#177047", label="Support top"),
    Line2D([], [], marker="o", ls="", color="#913751", label="Void floor"),
    Line2D([], [], marker="x", ls="", color=DARK, label="Go2 root"),
  ], loc="outside lower center", ncol=3)
  fig.savefig(directory / "stones_scandots.png", dpi=160)
  plt.close(fig)


def _sweep_coverage(layout, scan_offsets: np.ndarray, supports) -> dict:
  """Count misses for stones whose centers are well inside the forward scan region."""
  start_x = layout.spawn[0]
  last_x = layout.length - layout.platform_length + 0.05
  num_x = round((last_x - start_x) / 0.025) + 1
  x, y = np.meshgrid(np.linspace(start_x, last_x, num_x), np.linspace(-0.16, 0.16, 9))
  roots = np.column_stack((x.ravel(), y.ravel()))
  yaw_degrees = range(-45, 46, 5)
  stones = supports[1:-1]
  centers = np.array([s.center for s in stones])
  x0, x1, y0, y1 = np.array([s.bounds for s in stones]).T
  eligible = missed = 0
  for degrees in yaw_degrees:
    yaw = radians(degrees)
    rotation = np.array(((cos(yaw), -sin(yaw)), (sin(yaw), cos(yaw))))
    centers_body = (centers[None] - roots[:, None]) @ rotation
    cx, cy = centers_body[..., 0], centers_body[..., 1]
    in_front = (cx >= 0.15) & (cx <= 0.90) & (np.abs(cy) <= 0.45)
    scan = roots[:, None] + scan_offsets @ rotation.T
    sx, sy = scan[..., 0, None], scan[..., 1, None]
    eps = RECTANGLE_TOLERANCE
    hits = (sx >= x0 - eps) & (sx <= x1 + eps) & (sy >= y0 - eps) & (sy <= y1 + eps)
    eligible += int(in_front.sum())
    missed += int((in_front & ~hits.any(axis=1)).sum())
  return {
    "root_poses": len(roots) * len(yaw_degrees), "eligible_stone_poses": eligible,
    "missed_stone_poses": missed, "miss_rate": missed / eligible,
  }


@torch.inference_mode()
def inspect(directory: Path, device: str) -> dict:
  """Park two Go2 worlds at identical local poses on distinct terrain columns."""
  directory.mkdir(parents=True, exist_ok=True)
  cfg = stones_teacher_env_cfg(play=True, columns=2)
  cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg, device=device)
  try:
    command = state(env)
    env.reset()
    offset = command.course_offset(command.env_index)
    if torch.allclose(offset[0], offset[1]):
      raise AssertionError("Scandots inspection needs distinct world offsets.")
    model = copy(env.sim.mj_model)
    terrain_body = model.body("terrain").id
    model.geom_group[:] = np.where(model.geom_bodyid == terrain_body, 0, 1)
    geom_group = np.array((1, 0, 0, 0, 0, 0), dtype=np.uint8)
    mj_data = mujoco.MjData(model)
    mujoco.mj_forward(model, mj_data)
    direction = np.array((0.0, 0.0, -1.0))
    geom_id = np.zeros(1, dtype=np.int32)
    scan_offsets = torch.stack((command.scan_x, command.scan_y), dim=-1).cpu().numpy()
    nominal = course_supports(original_target)
    centers = command.support_centers[command.terrain_levels, command.terrain.terrain_types].cpu().numpy()
    world_supports = [
      tuple(replace(support, center=tuple(map(float, xy))) for support, xy in zip(nominal, row[:, :2], strict=True))
      for row in centers
    ]
    supports = world_supports[0]
    poses = [
      ("Start", *supports[0].center, 0.0),
      *(
        (f"Near stone {support.id}", support.center[0] - 0.13,
         copysign(0.04, support.center[1]), copysign(15.0, support.center[1]))
        for support in supports[1:-1]
      ),
      ("Finish", *supports[-1].center, 0.0),
    ]
    cases = []
    max_height_error = 0.0
    max_offset_error = 0.0
    edge_rays_adjusted = 0
    offsets = offset.cpu().numpy()

    def ray_height(point: np.ndarray) -> float:
      distance = mujoco.mj_ray(model, mj_data, point, direction, geom_group, 1, -1, geom_id)
      if distance < 0 or model.geom_bodyid[geom_id[0]] != terrain_body:
        raise AssertionError(f"Scandot at {point[:2]} missed terrain.")
      return point[2] - distance

    for name, x, y, yaw in poses:
      half = radians(yaw) / 2
      root = torch.tensor((x, y, 0.42, cos(half), 0, 0, sin(half)), device=device).repeat(2, 1)
      root[:, :3] += offset
      command.robot.write_root_link_pose_to_sim(root)
      command.robot.write_joint_state_to_sim(
        command.robot.data.default_joint_pos, torch.zeros_like(command.robot.data.default_joint_pos),
      )
      env.sim.forward()
      command.compute(dt=0.0)
      samples_xy = (command.scan_xy - offset[:, None, :2]).cpu().numpy()
      heights = command.scan.cpu().numpy()
      ids = command.scan_support.cpu().numpy()
      observed = command.actor_observation[:, PROPRIO:PROPRIO + SCAN].cpu().numpy()
      max_offset_error = max(max_offset_error, float(np.abs(samples_xy[0] - samples_xy[1]).max()))
      np.testing.assert_allclose(samples_xy[0], samples_xy[1], atol=1e-5)
      expected = np.empty_like(heights)
      for e, row in enumerate(command.scan_xy.cpu().numpy()):
        ray_z = float(root[e, 2]) + 1.5
        for i, (sx, sy) in enumerate(row):
          point = np.array((sx, sy, ray_z))
          height = ray_height(point)
          support_id = ids[e, i]
          if support_id >= 0 and abs(height - heights[e, i]) > 1e-5:
            x0, x1, y0, y1 = world_supports[e][support_id].bounds
            lower = np.array((x0, y0)) + offsets[e, :2]
            upper = np.array((x1, y1)) + offsets[e, :2]
            eps = RECTANGLE_TOLERANCE
            if np.all((point[:2] >= lower - eps) & (point[:2] <= upper + eps)):
              # MuJoCo rays see a sharp edge; Scandots use a small XY tolerance.
              point[:2] = np.clip(point[:2], lower + eps, upper - eps)
              height = ray_height(point)
              edge_rays_adjusted += 1
          expected[e, i] = height
      max_height_error = max(max_height_error, float(np.abs(heights - expected).max()))
      np.testing.assert_allclose(heights, expected, atol=1e-5)
      np.testing.assert_allclose(observed, np.clip(0.42 - 0.30 - expected, -1, 1), atol=1e-6)
      if (ids[0] < 0).any() and (ids[0] >= 0).any():
        assert observed[0, ids[0] < 0].min() > observed[0, ids[0] >= 0].max()
      cases.append({
        "name": name, "root": [x, y, 0.42], "yaw_degrees": yaw,
        "stone_counts": [int((ids[0] == i).sum()) for i in range(1, NUM_STONES + 1)],
        "start_count": int((ids[0] == 0).sum()), "finish_count": int((ids[0] == NUM_STONES + 1).sum()),
        "floor_count": int((ids[0] == -1).sum()),
        "samples": np.column_stack((samples_xy[0], heights[0], ids[0], observed[0])).tolist(),
      })
  finally:
    env.close()

  _write_geometry_plot(directory, supports)
  _write_scan_plot(directory, cases, supports)
  with (directory / "scandots.csv").open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(("pose", "index", "x_m", "y_m", "z_m", "support_id", "actor_value"))
    for case in cases:
      for i, (x, y, z, support, actor) in enumerate(case["samples"]):
        writer.writerow((case["name"], i, f"{x:.6f}", f"{y:.6f}", f"{z:.6f}", int(support), f"{actor:.6f}"))
  report = {
    "layout": asdict(original_target),
    "supports": [dict(asdict(s), bounds=s.bounds, safe_bounds=s.safe_bounds) for s in supports],
    "supports_by_world": [[dict(asdict(s), bounds=s.bounds) for s in row] for row in world_supports],
    "world_offsets": offset.cpu().tolist(), "max_world_offset_error_m": max_offset_error,
    "max_collision_ray_height_error_m": max_height_error,
    "collision_rays_adjusted_at_edge": edge_rays_adjusted,
    "poses": [{k: v for k, v in case.items() if k != "samples"} for case in cases],
    "coverage_sweep": {
      "original_target": _sweep_coverage(original_target, scan_offsets, supports),
      "curriculum_level_0": _sweep_coverage(
        training_curriculum[0], scan_offsets,
        course_supports(training_curriculum[0], rng=np.random.default_rng(1)),
      ),
    },
  }
  (directory / "scandots_summary.json").write_text(json.dumps(report, indent=2) + "\n")
  return report


@torch.inference_mode()
def evaluate(
  checkpoint: Path | None, *, seed: int, device: str, num_envs: int, episodes: int,
  speed: float | None, terrain_level: int | None = None, student: bool = False,
) -> dict:
  num_envs = min(num_envs, episodes)
  layout = original_target if terrain_level is None else training_curriculum[terrain_level]
  if student:
    from src.parkour_student.checkpoint import checkpoint_depth_cfg, load_student
    from src.parkour_student.environment import ParkourDepthEnv, student_env_cfg
    from src.parkour_student.policy import StudentController

    if checkpoint is None:
      raise ValueError("Student evaluation requires a Stones Student checkpoint.")
    model, payload = load_student(checkpoint, device, stones=True)
    cfg = student_env_cfg(stones=True, play=True, num_envs=num_envs, seed=seed,
                          terrain_level=terrain_level, depth_cfg=checkpoint_depth_cfg(payload))
  else:
    cfg = stones_teacher_env_cfg(play=True, curriculum=False, target=layout)
  cfg.seed = seed
  cfg.scene.num_envs = num_envs
  cfg.auto_reset = False
  if speed is not None:
    cfg.commands["parkour"].speed_range = (speed, speed)
  env = (ParkourDepthEnv if student else ManagerBasedRlEnv)(cfg, device=device)
  try:
    wrapper = RslRlVecEnvWrapper(env)
    command = state(env)
    if student:
      policy = StudentController(model.eval())
    elif checkpoint is not None:
      runner = ParkourRunner(wrapper, asdict(stones_teacher_runner_cfg()), device=device)
      runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
      policy = runner.get_inference_policy(device=device)
    else:
      action = torch.zeros((num_envs, wrapper.num_actions), device=device)
      policy = lambda obs: action
    obs, _ = wrapper.reset()
    outcomes = []
    # Each world has a preassigned quota so fast failures cannot crowd out long episodes.
    remaining = [episodes // num_envs + int(i < episodes % num_envs) for i in range(num_envs)]
    speeds = [[] for _ in range(num_envs)]
    entry_speed = [None] * num_envs
    end_x = layout.length - layout.platform_length
    while len(outcomes) < episodes:
      obs, _, done, _ = wrapper.step(policy(obs))
      xy = (command.pos - command.course_offset(command.env_index))[:, :2]
      direction = torch.nn.functional.normalize(command.target, dim=1)
      projected = (direction * command.velocity_w[:, :2]).sum(dim=1)
      for i, (x, y, v) in enumerate(torch.column_stack((xy, projected)).tolist()):
        if layout.platform_length <= x < end_x and abs(y) <= layout.width / 2:
          speeds[i].append(v)
        if end_x <= x <= layout.length and abs(y) <= layout.width / 2 and entry_speed[i] is None:
          entry_speed[i] = v
      done_ids = done.nonzero().flatten()
      if len(done_ids) == 0:
        continue
      for env_id in done_ids.tolist():
        if remaining[env_id] == 0:
          continue
        remaining[env_id] -= 1
        outcomes.append({
          "obstacle_samples": len(speeds[env_id]),
          "median_projected_mps": float(np.median(speeds[env_id])) if speeds[env_id] else None,
          "steps_above_0_75_mps": sum(v > 0.75 for v in speeds[env_id]),
          "platform_entry_projected_mps": entry_speed[env_id],
          "success": bool(command.success[env_id]),
          "finish": bool(command.finish[env_id]),
          "fell_or_left": bool(command.fall[env_id]),
          "timeout": bool(env.termination_manager.get_term("course_timeout")[env_id]),
          "visited_ids": (command.visited[env_id].nonzero().flatten() + 1).tolist(),
          "max_progress_m": float(command.best_x[env_id] - original_target.spawn[0]),
          "time_s": int(env.episode_length_buf[env_id]) * env.step_dt,
        })
      for i in done_ids.tolist():
        speeds[i].clear()
        entry_speed[i] = None
      if len(outcomes) < episodes:
        env.reset(env_ids=done_ids)
        obs = wrapper.get_observations()
    return {
      "policy": str(checkpoint) if checkpoint else "zero action",
      "preset": "original_target" if terrain_level is None else f"L{terrain_level}", "speed_command_mps": speed, "episodes": episodes, "seed": seed,
      "required_stones": command.cfg.required_stones,
      "success_rate": sum(o["success"] for o in outcomes) / episodes,
      "finish_rate": sum(o["finish"] for o in outcomes) / episodes,
      "mean_stones_visited": sum(len(o["visited_ids"]) for o in outcomes) / episodes,
      "stone_visit_rates": [sum(i in o["visited_ids"] for o in outcomes) / episodes for i in range(1, NUM_STONES + 1)],
      "outcomes": outcomes,
    }
  finally:
    env.close()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint-file", type=Path)
  parser.add_argument("--student", action="store_true", help="Evaluate a visual Stones Student.")
  parser.add_argument("--zero", action="store_true", help="Evaluate a zero-action baseline.")
  parser.add_argument("--inspect-dir", type=Path, help="Write geometry, Scandots plots and raw samples.")
  parser.add_argument("--output", type=Path, help="Write evaluation JSON.")
  parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  parser.add_argument("--num-envs", type=int, default=8)
  parser.add_argument("--episodes", type=int, default=32)
  parser.add_argument("--seed", type=int, default=1)
  parser.add_argument("--terrain-level", type=int, choices=range(len(training_curriculum)))
  parser.add_argument("--speed", type=float, help="Fix the forward speed command in m/s.")
  args = parser.parse_args()
  if not (args.checkpoint_file or args.zero or args.inspect_dir):
    parser.error("Provide --checkpoint-file, --zero, or --inspect-dir.")
  if args.student and not args.checkpoint_file:
    parser.error("--student requires --checkpoint-file.")
  if args.checkpoint_file and args.zero:
    parser.error("Choose a checkpoint or --zero.")
  if min(args.num_envs, args.episodes) < 1:
    parser.error("Environment and episode counts must be positive.")
  if args.speed is not None and not 0 < args.speed <= torch.finfo(torch.float32).max:
    parser.error("Speed must be positive and representable in float32.")
  if args.device == "cpu":
    torch.set_num_threads(min(4, torch.get_num_threads()))
  if args.inspect_dir:
    report = inspect(args.inspect_dir, args.device)
    print(json.dumps(report["poses"], indent=2))
  if args.checkpoint_file or args.zero:
    result = evaluate(
      args.checkpoint_file, seed=args.seed, device=args.device, num_envs=args.num_envs,
      episodes=args.episodes, speed=args.speed, terrain_level=args.terrain_level, student=args.student,
    )
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
      args.output.parent.mkdir(parents=True, exist_ok=True)
      args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
  main()
