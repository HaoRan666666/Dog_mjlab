"""Course navigation and physical foothold tracking for the Stones Teacher."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from mjlab.managers import CommandTerm, CommandTermCfg

from src.tasks.extreme_parkour import mdp as shared
from src.terrains.extreme_parkour_stones import (
  NUM_STONES, SUPPORT_CENTERS, StonesTerrainCfg, course_supports, training_curriculum,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer

FINISH_ID = NUM_STONES + 1
CONTACT_SLOTS = 4
RECTANGLE_TOLERANCE = 1e-6


def inside_rectangles(xy: torch.Tensor, bounds: torch.Tensor) -> torch.Tensor:
  """Compare [env, ..., xy] points against each rectangle in [env, support, 4]."""
  expanded = bounds.view(bounds.shape[0], *([1] * (xy.ndim - 2)), bounds.shape[1], 4)
  x, y = xy.unbind(dim=-1)
  xmin, xmax, ymin, ymax = expanded.unbind(dim=-1)
  eps = RECTANGLE_TOLERANCE
  return (
    (x[..., None] >= xmin - eps) & (x[..., None] <= xmax + eps)
    & (y[..., None] >= ymin - eps) & (y[..., None] <= ymax + eps)
  )


def support_edge_contacts(
  xy: torch.Tensor, contacts: torch.Tensor, bounds: torch.Tensor, safe_bounds: torch.Tensor,
) -> torch.Tensor:
  edge = inside_rectangles(xy, bounds) & ~inside_rectangles(xy, safe_bounds)
  return (contacts & edge.any(dim=-1)).sum(dim=1)


def top_contacts(
  foot_pos: torch.Tensor, foot_radius: torch.Tensor, contact_pos: torch.Tensor,
  force: torch.Tensor, normal: torch.Tensor, found: torch.Tensor,
  safe_bounds: torch.Tensor, top_z: torch.Tensor,
) -> torch.Tensor:
  """Return [env, foot, support] validity from foot–terrain contact slots."""
  foot_on_top = (foot_pos[..., 2] - foot_radius - top_z[:, None]).abs() <= 0.03
  # MJLab reports normals from the primary foot towards the secondary terrain.
  physical = (
    (found > 0) & (force[..., 0] >= 2.0) & (normal[..., 2] <= -0.8)
    & ((contact_pos[..., 2] - top_z[:, None, None]).abs() <= 0.015)
  )
  return (
    physical[..., None]
    & inside_rectangles(contact_pos[..., :2], safe_bounds)
    & inside_rectangles(foot_pos[..., :2], safe_bounds)[:, :, None, :]
    & foot_on_top[:, :, None, None]
  ).any(dim=2)


@dataclass(kw_only=True)
class StonesCommandCfg(CommandTermCfg):
  resampling_time_range: tuple[float, float] = (6.0, 6.0)
  speed_range: tuple[float, float] = (0.3, 0.8)
  required_stones: int = NUM_STONES

  def build(self, env: ManagerBasedRlEnv) -> StonesCommand:
    return StonesCommand(self, env)


class StonesCommand(shared.GapCommand):
  """Reuse the Gap observation assembler and robot state accessors."""

  cfg: StonesCommandCfg

  def __init__(self, cfg: StonesCommandCfg, env: ManagerBasedRlEnv):
    CommandTerm.__init__(self, cfg, env)
    if not 1 <= cfg.required_stones <= NUM_STONES:
      raise ValueError(f"required_stones must be between 1 and {NUM_STONES}.")
    self.robot = env.scene["robot"]
    self.terrain = env.scene.terrain
    assert self.terrain is not None and self.terrain.terrain_origins is not None
    terrain_cfg = self.terrain.cfg.terrain_generator
    assert terrain_cfg is not None
    sub_terrains = tuple(terrain_cfg.sub_terrains.values())
    sub_cfg = sub_terrains[0]
    assert isinstance(sub_cfg, StonesTerrainCfg)
    if any(
      not isinstance(sub, StonesTerrainCfg) or sub.layouts != sub_cfg.layouts or sub.backend != "box"
      for sub in sub_terrains
    ):
      raise ValueError("Stones Teacher requires identical box layouts across columns.")
    if terrain_cfg.num_rows != len(sub_cfg.layouts):
      raise ValueError("Stones Teacher needs one terrain row per layout.")
    if len(sub_cfg.layouts) > 1 and (
      not terrain_cfg.curriculum or terrain_cfg.difficulty_range != (0.0, 1.0)
    ):
      raise ValueError("Stones Teacher curriculum needs the full difficulty range in row order.")

    self.layouts = sub_cfg.layouts
    # Fixed-level playback stores the selected layout in terrain row zero.
    self.edge_penalty_enabled = torch.tensor(
      [layout == training_curriculum[4] for layout in self.layouts], device=self.device,
    )
    courses = [course_supports(layout) for layout in self.layouts]
    self.spawn = self._tensor([layout.spawn for layout in self.layouts])
    course_origins = self.terrain.terrain_origins - self.spawn[:, None]
    self.support_centers = self.terrain.flat_patches[SUPPORT_CENTERS] - course_origins[:, :, None]
    nominal = self._tensor([[support.center for support in course] for course in courses])
    shift = (self.support_centers[..., :2] - nominal[:, None])[..., (0, 0, 1, 1)]
    self.bounds = self._tensor([[support.bounds for support in course] for course in courses])[:, None] + shift
    self.safe_bounds = (
      self._tensor([[support.safe_bounds for support in course] for course in courses])[:, None] + shift
    )
    self.void_height = self._tensor([layout.void_floor_z for layout in self.layouts])
    self.length = self._tensor([layout.length for layout in self.layouts])
    self.width = self._tensor([layout.width for layout in self.layouts])
    waypoint_x = []
    for layout, course in zip(self.layouts, courses, strict=True):
      waypoint_x.append([
        layout.platform_length * (0.65 / 0.8),
        *(0.5 * (a.center[0] + b.center[0]) for a, b in zip(course[1:-2], course[2:-1], strict=True)),
        course[-1].center[0],
      ])
    self.waypoints = self._tensor(waypoint_x)
    self.env_index = torch.arange(self.num_envs, device=self.device)

    def zeros(*shape, dtype=torch.float32):
      return torch.zeros((self.num_envs, *shape), device=self.device, dtype=dtype)

    self.goal_index = zeros(dtype=torch.long)
    self.goal_timer = zeros(dtype=torch.long)
    self._command = zeros(4)
    self.target = zeros(2)
    self.target_yaw = zeros(2)
    self.delta_yaw = zeros(2)
    self.scan = zeros(shared.SCAN)
    self.scan_xy = zeros(shared.SCAN, 2)
    self.scan_support = zeros(shared.SCAN, dtype=torch.long)
    self.history = zeros(shared.HISTORY, shared.CRITIC_HISTORY_PROPRIO + 3)
    self.observation = zeros(shared.CRITIC_OBS_DIM)
    self.actor_observation = zeros(shared.OBS_DIM)
    self.privileged = zeros(shared.PRIVILEGED)
    self.last_joint_vel = zeros(12)
    self.last_torques = zeros(12)
    self.torques = zeros(12)
    self.rpy = zeros(3)
    self.lin_vel_b = zeros(3)
    self.ang_vel_b = zeros(3)
    self.velocity_w = zeros(3)
    self.foot_forces = zeros(4, 3)
    self.feet_edge_count = zeros()
    self.previous_contacts = zeros(4, dtype=torch.bool)
    self.contacts = zeros(4, dtype=torch.bool)
    self.attempted_step = zeros(dtype=torch.bool)
    self.visited = zeros(NUM_STONES, dtype=torch.bool)
    self.valid_contacts = zeros(4, NUM_STONES + 2, dtype=torch.bool)
    self.new_landings = zeros()
    self.best_x = zeros()
    self.progress_delta = zeros()
    self.finish = zeros(dtype=torch.bool)
    self.success = zeros(dtype=torch.bool)
    self.fall = zeros(dtype=torch.bool)
    self.floor_contact_seen = zeros(dtype=torch.bool)
    for name in env.cfg.rewards["parkour"].params["weights"]:
      self.metrics[f"reward/{name}"] = zeros()
    self.metrics.update(finish=zeros(), success=zeros(), stones_visited=zeros())

    self.foot_sensor = env.scene["parkour_feet"]
    self.collision_sensor = env.scene["parkour_body"]
    self.top_sensor = env.scene["stones_top"]
    self.site_ids = self.robot.find_sites(shared.FEET, preserve_order=True)[0]
    self.foot_channels = self._channels(self.foot_sensor.primary_names, shared.FOOT_GEOMS)
    self.top_channels = self._channels(self.top_sensor.primary_names, shared.FOOT_GEOMS)
    self.collision_groups = self._collision_groups(self.collision_sensor.primary_names)
    hip_names = tuple(f"{leg}_hip_collision" for leg in shared.FEET)
    hip_channels = self._channels(self.collision_sensor.primary_names, hip_names)
    self.collision_groups[hip_channels, [1, 2, 3, 4]] = 1
    self.collision_groups = self.collision_groups.bool()
    foot_ids = self.robot.find_geoms(shared.FOOT_GEOMS, preserve_order=True)[0]
    geom_ids = self.robot.data.indexing.geom_ids[foot_ids].cpu().numpy()
    self.foot_radius = self._tensor(env.sim.mj_model.geom_size[geom_ids, 0])
    x = self._tensor((-0.45, -0.30, -0.15, 0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.05, 1.20))
    y = self._tensor((-0.75, -0.60, -0.45, -0.30, -0.15, 0, 0.15, 0.30, 0.45, 0.60, 0.75))
    self.scan_x, self.scan_y = (axis.flatten() for axis in torch.meshgrid(x, y, indexing="ij"))
    self.qadr = self.robot.data.indexing.free_joint_q_adr
    self.vadr = self.robot.data.indexing.free_joint_v_adr

  def _tensor(self, data) -> torch.Tensor:
    return torch.as_tensor(data, dtype=torch.float32, device=self.device)

  @property
  def terrain_levels(self) -> torch.Tensor:
    return self.terrain.terrain_levels

  def course_offset(self, env_ids: torch.Tensor) -> torch.Tensor:
    return self.terrain.env_origins[env_ids] - self.spawn[self.terrain_levels[env_ids]]

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    self._command[env_ids, 0] = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.speed_range)

  def _targets(self, env_ids: torch.Tensor) -> torch.Tensor:
    level = self.terrain_levels[env_ids]
    indices = self.goal_index[env_ids, None] + torch.arange(2, device=self.device)
    x = self.waypoints[level[:, None], indices.clamp(max=self.waypoints.shape[1] - 1)]
    local = torch.stack((x, torch.zeros_like(x)), dim=-1)
    return local + self.course_offset(env_ids)[:, None, :2]

  def reset(self, env_ids: torch.Tensor) -> dict[str, float]:
    result = CommandTerm.reset(self, env_ids)
    for tensor in (
      self.goal_index, self.goal_timer, self.history, self.torques, self.last_torques, self.previous_contacts,
      self.contacts, self.foot_forces, self.attempted_step, self.visited, self.valid_contacts,
      self.feet_edge_count, self.new_landings, self.progress_delta, self.finish, self.success, self.fall, self.floor_contact_seen,
    ):
      tensor[env_ids] = 0
    self.best_x[env_ids] = self.spawn[self.terrain_levels[env_ids], 0]
    return result

  def _measure_heights(self, env_ids: torch.Tensor, quat: torch.Tensor, pos: torch.Tensor) -> None:
    if not len(env_ids):
      return
    w, z = quat[env_ids, 0], quat[env_ids, 3]
    norm = (w.square() + z.square()).clamp_min(1.0e-12)
    cos = ((w.square() - z.square()) / norm)[:, None]
    sin = (2 * w * z / norm)[:, None]
    offset = self.course_offset(env_ids)
    local = pos[env_ids] - offset
    x = local[:, 0:1] + cos * self.scan_x - sin * self.scan_y
    y = local[:, 1:2] + sin * self.scan_x + cos * self.scan_y
    xy = torch.stack((x, y), dim=-1)
    level = self.terrain_levels[env_ids]
    inside = inside_rectangles(xy, self.bounds[level, self.terrain.terrain_types[env_ids]])
    self.scan_xy[env_ids] = xy + offset[:, None, :2]
    support_ids = torch.arange(NUM_STONES + 2, device=self.device)
    self.scan_support[env_ids] = torch.where(inside, support_ids, -1).amax(dim=-1)
    self.scan[env_ids] = (
      torch.where(inside.any(dim=-1), self.spawn[level, 2:3], self.void_height[level, None])
      + offset[:, 2:3]
    )

  def floor_contacts(self) -> torch.Tensor:
    data = self.top_sensor.data
    assert data.pos is not None and data.force is not None
    assert data.normal is not None and data.found is not None
    level = self.terrain_levels
    top = self.spawn[level, 2]
    floor = self.void_height[level]
    tolerance = (0.5 * (top - floor)).clamp(max=0.015)
    world_floor = self.terrain.env_origins[:, 2] + (floor - top)
    return (
      (data.found > 0) & (data.force[..., 0] >= 2.0) & (data.normal[..., 2] <= -0.8)
      & (data.pos[..., 2] <= (world_floor + tolerance)[:, None])
    ).any(dim=1)

  def _update_contacts(self, level: torch.Tensor, offset: torch.Tensor) -> None:
    self.foot_forces[:] = self.foot_sensor.data.force[:, self.foot_channels]
    contact = self.foot_forces.norm(dim=-1) > 2.0
    self.contacts[:] = contact | self.previous_contacts
    self.previous_contacts[:] = contact

    data = self.top_sensor.data
    assert data.pos is not None and data.force is not None
    assert data.normal is not None and data.found is not None
    foot_pos = self.robot.data.site_pos_w[:, self.site_ids] - offset[:, None, :]
    tile = (level, self.terrain.terrain_types)
    safe_bounds = self.safe_bounds[tile]
    self.feet_edge_count[:] = self.edge_penalty_enabled[level] * support_edge_contacts(
      foot_pos[..., :2], self.contacts, self.bounds[tile], safe_bounds,
    )
    slots = data.pos.reshape(self.num_envs, 4, CONTACT_SLOTS, 3)[:, self.top_channels]
    contact_pos = slots - offset[:, None, None, :]
    force = data.force.reshape(self.num_envs, 4, CONTACT_SLOTS, 3)[:, self.top_channels]
    normal = data.normal.reshape(self.num_envs, 4, CONTACT_SLOTS, 3)[:, self.top_channels]
    found = data.found.reshape(self.num_envs, 4, CONTACT_SLOTS)[:, self.top_channels]
    self.valid_contacts[:] = top_contacts(
      foot_pos, self.foot_radius, contact_pos, force, normal, found,
      safe_bounds, self.spawn[level, 2],
    )
    landed = self.valid_contacts[:, :, 1:FINISH_ID].any(dim=1)
    self.new_landings[:] = (landed & ~self.visited).sum(dim=1)
    self.visited |= landed

  def advance(self) -> None:
    self._root_state()
    self.last_torques.copy_(self.torques)
    self.torques.copy_(self.robot.data.qfrc_actuator)
    level = self.terrain_levels
    offset = self.course_offset(self.env_index)
    local = self.pos - offset
    targets = self._targets(self.env_index) - self.pos[:, None, :2]
    # Match Gap's accumulated proximity time and its pre-switch target for this step.
    switch = self.goal_timer > 0.1 / self._env.step_dt
    self.goal_index += switch.long()
    self.goal_timer[switch] = 0
    self.goal_timer += (targets[:, 0].norm(dim=-1) < 0.2).long()
    self.target[:] = targets[:, 0]
    self.target_yaw[:] = torch.atan2(targets[..., 1], targets[..., 0])
    self.time_left -= self._env.step_dt
    self._resample((self.time_left <= 0.0).nonzero().flatten())

    self._update_contacts(level, offset)
    floor_contact = self.floor_contact_seen | self.floor_contacts()
    self.floor_contact_seen.zero_()
    x, y, z = local.unbind(dim=1)
    top_z = self.spawn[level, 2]
    self.fall[:] = (
      (self.rpy[:, :2].abs() > 1.5).any(dim=1) | (z < top_z - 0.25)
      | (y.abs() > self.width[level] / 2 + 0.20)
      | (x < -0.25) | (x > self.length[level] + 0.25) | floor_contact
    )
    self.finish[:] = (self.goal_index >= self.waypoints.shape[1]) & ~self.fall
    visited = self.visited.sum(dim=1)
    self.success[:] = self.finish & (visited >= self.cfg.required_stones)
    self.metrics["finish"][:] = self.finish
    self.metrics["success"][:] = self.success
    self.metrics["stones_visited"][:] = visited

    next_best = torch.maximum(self.best_x, torch.minimum(x, self.waypoints[level, -1]))
    self.progress_delta[:] = torch.where(
      (y.abs() <= self.width[level] / 2) & ~self.fall, next_best - self.best_x, 0.0,
    )
    self.best_x += self.progress_delta
    self.attempted_step.fill_(True)

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    for env_id in visualizer.get_env_indices(self.num_envs):
      ids = self.env_index[env_id:env_id + 1]
      targets = self._targets(ids)[0]
      top = self.terrain.env_origins[env_id, 2]
      z = top.expand_as(targets[:, :1]) + 0.08
      for point in torch.cat((targets, z), dim=-1).cpu().numpy():
        visualizer.add_sphere(point, radius=0.035, color=(1.0, 0.5, 0.15, 1.0))
      points = torch.cat((self.scan_xy[env_id], self.scan[env_id, :, None]), dim=-1)
      on_top = self.scan_support[env_id].ge(0).cpu().tolist()
      for point, high in zip(points.cpu().numpy(), on_top, strict=True):
        visualizer.add_sphere(
          point, radius=0.012,
          color=(0.22, 0.9, 0.36, 1.0) if high else (0.8, 0.25, 0.32, 1.0),
        )


def state(env: ManagerBasedRlEnv) -> StonesCommand:
  return cast(StonesCommand, env.command_manager.get_term("parkour"))


def record_floor_contact(env: ManagerBasedRlEnv) -> torch.Tensor:
  command = state(env)
  contact = command.floor_contacts()
  # Keep a loaded floor contact even if the foot lifts before the policy step ends.
  command.floor_contact_seen |= contact
  return contact.float()


def fall_or_leave_course(env: ManagerBasedRlEnv) -> torch.Tensor:
  command = state(env)
  # MJLab calls this first, after physics and before the other terminal tests and rewards.
  command.advance()
  return command.fall


def finish_course(env: ManagerBasedRlEnv) -> torch.Tensor:
  return state(env).finish


def course_timeout(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.episode_length_buf >= env.max_episode_length


def curriculum(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
  command = state(env)
  terrain = command.terrain
  done = env.termination_manager.dones[env_ids] & command.attempted_step[env_ids]
  ids = env_ids[done]
  levels = terrain.terrain_levels[ids]
  up = command.success[ids] & (levels < len(command.layouts) - 1)
  down = (command.visited[ids].sum(dim=1) < 2) & (levels > 0)
  terrain.update_env_origins(ids, up, down)
  return {
    "mean_level": terrain.terrain_levels.float().mean(),
    "promoted": up.sum(),
    "demoted": down.sum(),
  }


def tracking_goal_vel(projected_speed: torch.Tensor, commanded_speed: torch.Tensor) -> torch.Tensor:
  """Reward progress along the waypoint direction up to the commanded speed."""
  return torch.minimum(projected_speed, commanded_speed) / (commanded_speed + 1.0e-5)


# Trial weights for the new course. Dense base motion retains Gap's dt scaling.
def motion_reward(env: ManagerBasedRlEnv, exponential_tracking: bool = False) -> torch.Tensor:
  command = state(env)
  direction = command.target / (command.target.norm(dim=1, keepdim=True) + 1.0e-5)
  speed = command.command[:, 0]
  projected_speed = (command.velocity_w[:, :2] * direction).sum(dim=1)
  yaw_error = command.target_yaw[:, 0] - command.rpy[:, 2]
  yaw_error = (yaw_error + torch.pi) % (2 * torch.pi) - torch.pi
  data = command.robot.data
  joints = command.action_term.target_ids
  dof_error = (data.joint_pos[:, joints] - data.default_joint_pos[:, joints]).square()
  actions = env.action_manager
  terms = {
    "tracking_goal_vel": (
      torch.exp(-((projected_speed - speed) / 0.5).square()) if exponential_tracking
      else tracking_goal_vel(projected_speed, speed)
    ),
    "tracking_yaw": (-yaw_error.abs()).exp(),
    "lin_vel_z": 0.5 * command.lin_vel_b[:, 2].square(),
    "ang_vel_xy": command.ang_vel_b[:, :2].square().sum(dim=1),
    "dof_acc": ((command.last_joint_vel - data.joint_vel) / env.step_dt).square().sum(dim=1),
    "action_rate": (actions.action - actions.prev_action).norm(dim=1),
    "delta_torques": (command.torques - command.last_torques).square().sum(dim=1),
    "torques": command.torques.square().sum(dim=1),
    "hip_pos": dof_error[:, ::3].sum(dim=1),
    "dof_error": dof_error.sum(dim=1),
    "feet_stumble": (
      command.foot_forces[..., :2].norm(dim=-1) > 4 * command.foot_forces[..., 2].abs()
    ).any(dim=1),
  }
  total = sum(value * (shared.REWARD_WEIGHTS[name] * env.step_dt) for name, value in terms.items())
  torch._assert_async(torch.isfinite(total).all(), "Non-finite Stones Teacher motion reward")
  return total


def illegal_body_contact(env: ManagerBasedRlEnv) -> torch.Tensor:
  command = state(env)
  loaded_geom = command.collision_sensor.data.force.norm(dim=-1) > 2.0
  return (loaded_geom[..., None] & command.collision_groups).any(dim=1).sum(dim=1)


def fall_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
  return state(env).fall


def total_reward(env: ManagerBasedRlEnv, weights: dict[str, float], exponential_tracking: bool = False) -> torch.Tensor:
  command = state(env)
  terms = {
    "motion": motion_reward(env, exponential_tracking),
    "illegal_body_contact": illegal_body_contact(env),
    "fall": fall_penalty(env),
    "feet_edge": command.feet_edge_count * env.step_dt,
  }
  if "route_progress" in weights:  # Opt-in comparison in the standalone ablation script.
    terms["route_progress"] = command.progress_delta
  total = torch.zeros_like(terms["motion"])
  for name, value in terms.items():
    weighted = value * weights[name]
    total += weighted
    command.metrics[f"reward/{name}"] += weighted / env.max_episode_length_s
  return total.clamp_min(0.0)
