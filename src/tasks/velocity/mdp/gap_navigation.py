"""Goal command and MDP terms for depth-based gap crossing."""

from dataclasses import dataclass
import math

import numpy as np
import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.tasks.velocity.mdp import illegal_contact
from mjlab.utils.lab_api.math import wrap_to_pi

from src.terrains.gap import GAP_EDGES

GOAL_COMMAND = "twist"  # Preserve the Stairs-Depth generated_commands observation term.
BOTTOM_CONTACT_SENSOR = "feet_gap_bottom"
FEET_CONTACT_SENSOR = "feet_ground_contact"
NONFOOT_CONTACT_SENSOR = "nonfoot_ground_touch"
SUCCESS_TERM = "gap_success"
BOTTOM_TERM = "gap_bottom_contact"


@dataclass(kw_only=True)
class GapGoalCommandCfg(CommandTermCfg):
  resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
  goal_distance_range: tuple[float, float] = (0.90, 1.35)
  goal_lateral_range: tuple[float, float] = (-0.28, 0.28)
  goal_heading_range: tuple[float, float] = (-0.10, 0.10)
  target_radius: float = 0.22

  def build(self, env):
    return GapGoalCommand(self, env)


def goal_in_base_yaw(displacement_w, yaw, goal_heading):
  """Robot-frame planar displacement and wrapped yaw error, in meters/radians."""
  dx, dy = displacement_w.unbind(dim=-1)
  cosine, sine = yaw.cos(), yaw.sin()
  return torch.stack(
    (cosine * dx + sine * dy, -sine * dx + cosine * dy,
     wrap_to_pi(goal_heading - yaw)),
    dim=-1,
  )


class GapGoalCommand(CommandTerm):
  """A sampled target on the far platform, fixed throughout the episode."""

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.robot = env.scene["robot"]
    self.terrain = env.scene.terrain
    assert self.terrain is not None and self.terrain.cfg.terrain_generator is not None
    self.tile_length, self.tile_breadth = self.terrain.cfg.terrain_generator.size
    feet = env.scene[FEET_CONTACT_SENSOR]
    sites = tuple(name.removesuffix("_foot_collision") for name in feet.primary_names)
    self.foot_ids, _ = self.robot.find_sites(sites, preserve_order=True)
    self._command = torch.zeros(self.num_envs, 3, device=self.device)
    self.goal_w = torch.zeros_like(self._command)
    self.goal_heading_w = torch.zeros(self.num_envs, device=self.device)
    self.edges_w = torch.zeros(self.num_envs, 2, 3, device=self.device)
    self.stable_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.landed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.success_rewarded = torch.zeros_like(self.landed)
    self.peak_landing_force = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self):
    return self._command

  @property
  def gap_width(self):
    return self.edges_w[:, 1, 0] - self.edges_w[:, 0, 0]

  @property
  def far_edge(self):
    return self.edges_w[:, 1, 0]

  @property
  def foot_pos_w(self):
    return self.robot.data.site_pos_w[:, self.foot_ids]

  def _resample_command(self, env_ids):
    self.edges_w[env_ids] = self.terrain.flat_patches[GAP_EDGES][
      self.terrain.terrain_levels[env_ids], self.terrain.terrain_types[env_ids]
    ]
    edges = self.edges_w[env_ids, 1]
    self.goal_w[env_ids] = edges
    draw = torch.empty(env_ids.numel(), device=self.device)
    self.goal_w[env_ids, 0] += draw.uniform_(*self.cfg.goal_distance_range)
    self.goal_w[env_ids, 1] += draw.uniform_(*self.cfg.goal_lateral_range)
    self.goal_heading_w[env_ids] = draw.uniform_(*self.cfg.goal_heading_range)
    self.stable_steps[env_ids] = 0
    self.landed[env_ids] = False
    self.success_rewarded[env_ids] = False
    self.peak_landing_force[env_ids] = 0.0

  def compute(self, dt):
    del dt
    # Only the reset path samples a new goal, including during long playback.
    self._update_command()

  def _update_metrics(self):
    pass

  def _update_command(self):
    data = self.robot.data
    self._command[:] = goal_in_base_yaw(
      self.goal_w[:, :2] - data.root_link_pos_w[:, :2],
      data.heading_w, self.goal_heading_w,
    )

  def _debug_vis_impl(self, visualizer):
    for i in visualizer.get_env_indices(self.num_envs):
      target = self.goal_w[i].cpu().numpy().copy()
      target[2] += 0.10
      yaw = self.goal_heading_w[i].item()
      heading = np.array([np.cos(yaw), np.sin(yaw), 0.0])
      visualizer.add_sphere(target, 0.055, (0.12, 0.9, 0.3, 0.85), label=f"goal_{i}")
      visualizer.add_arrow(target, target + 0.28 * heading, (0.12, 0.9, 0.3, 1.0),
                           label=f"goal_heading_{i}")


def gap_goal(env) -> GapGoalCommand:
  return env.command_manager.get_term(GOAL_COMMAND)


def gap_bottom_contact(env, min_force: float = 1.0):
  """Match only the named bottom geom, including short substep contacts."""
  contacts = env.scene[BOTTOM_CONTACT_SENSOR].data
  assert contacts.force_history is not None
  return contacts.force_history.norm(dim=-1).amax(dim=(1, 2)) >= min_force


def _far_platform_support(env, goal):
  feet = goal.foot_pos_w
  platform = goal.edges_w[:, 1]
  far = platform[:, 0:1]
  end = goal.terrain.env_origins[:, 0:1] + goal.tile_length / 2
  # The foot sphere must clear the vertical wall and stay inside this tile.
  inside = (
    (feet[..., 0] >= far + 0.04)
    & (feet[..., 0] <= end - 0.04)
    & ((feet[..., 1] - platform[:, 1:2]).abs() <= goal.tile_breadth / 2 - 0.04)
  )
  all_crossed = inside.all(dim=1) & (
    goal.robot.data.body_link_pos_w[..., 0] >= far + 0.12
  ).all(dim=1)
  contacts = env.scene[FEET_CONTACT_SENSOR].data
  assert contacts.found is not None and contacts.force is not None
  supported = (
    inside & ((feet[..., 2] - platform[:, 2:3]).abs() <= 0.075)
    # MJLab netforce is reported from the foot toward the contacted surface.
    & (contacts.found > 0) & (contacts.force[..., 2] < -2.0)
  )
  return all_crossed, supported


def nonfoot_ground_contact(env):
  """Detect terrain contact above 10 N on any non-foot collision geom."""
  return illegal_contact(env, sensor_name=NONFOOT_CONTACT_SENSOR)


def gap_success(env, *, hold_time_s: float = 0.2):
  """Require a settled body and four supported feet in the goal area."""
  goal = gap_goal(env)
  data = goal.robot.data
  crossed, supported = _far_platform_support(env, goal)
  position_error = (goal.goal_w[:, :2] - data.root_link_pos_w[:, :2]).norm(dim=1)
  heading_error = wrap_to_pi(goal.goal_heading_w - data.heading_w).abs()
  stable = (
    crossed & supported.all(dim=1) & ~nonfoot_ground_contact(env)
    & (position_error <= goal.cfg.target_radius)
    & (heading_error <= 0.35)
    & (data.projected_gravity_b[:, 2] <= -0.94)
    & (data.root_link_lin_vel_w.norm(dim=1) <= 0.35)
    & (data.root_link_ang_vel_w.norm(dim=1) <= 0.7)
  )
  # This term runs after the inherited conditions and the floor contact term.
  stable &= ~(env.termination_manager.terminated | env.termination_manager.time_outs)
  goal.stable_steps.copy_(torch.where(stable, goal.stable_steps + 1, 0))
  return goal.stable_steps >= math.ceil(hold_time_s / env.step_dt)


def goal_progress(env):
  goal = gap_goal(env)
  previous = goal.command[:, :2].norm(dim=1)
  current = (goal.goal_w[:, :2] - goal.robot.data.root_link_pos_w[:, :2]).norm(dim=1)
  return ((previous - current) / env.step_dt).clamp(-3.0, 3.0)


def edge_clearance_cost(env, *, margin: float = 0.06):
  """Penalize feet close to either lip at platform height or below."""
  goal = gap_goal(env)
  feet = goal.foot_pos_w
  edges = goal.edges_w[..., 0]
  distance = (feet[..., 0, None] - edges[:, None]).abs().amin(dim=-1)
  near_surface = feet[..., 2] <= goal.edges_w[:, :1, 2] + 0.05
  within_tile = (feet[..., 1] - goal.edges_w[:, :1, 1]).abs() <= goal.tile_breadth / 2
  return (((margin - distance) / margin).clamp(min=0.0) * (near_surface & within_tile)).sum(dim=1)


def stable_landing_bonus(env):
  """Reward the first controlled, supported landing wholly beyond the gap."""
  goal = gap_goal(env)
  crossed, supported = _far_platform_support(env, goal)
  data = goal.robot.data
  stable = (
    crossed & (supported.sum(dim=1) >= 3) & ~nonfoot_ground_contact(env)
    & (data.projected_gravity_b[:, 2] <= -0.90)
    & (data.root_link_lin_vel_w[:, 2].abs() <= 0.45)
    & (data.root_link_ang_vel_w.norm(dim=1) <= 2.5)
  )
  first = stable & ~goal.landed & ~(env.termination_manager.terminated & ~success_flag(env))
  goal.landed |= first
  return first.float()


def success_flag(env):
  manager = env.termination_manager
  if SUCCESS_TERM in manager.active_terms:
    return manager.get_term(SUCCESS_TERM)
  return torch.zeros_like(manager.terminated)


def success_bonus(env):
  goal = gap_goal(env)
  first = success_flag(env) & ~goal.success_rewarded
  goal.success_rewarded |= first
  return first.float()


def failure_penalty(env):
  return (env.termination_manager.terminated & ~success_flag(env)).float()

def sample_gap_variant(env, env_ids):
  """Choose a collision-backed width from the active level at reset."""
  terrain = env.scene.terrain
  assert terrain is not None and terrain.terrain_origins is not None
  columns = terrain.terrain_origins.shape[1]
  terrain.terrain_types[env_ids] = torch.randint(columns, (env_ids.numel(),), device=env.device)
  terrain.env_origins[env_ids] = terrain.terrain_origins[
    terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids]
  ]


def gap_landing_peak(env):
  """Peak per-foot force at first contact on the far platform, in newtons."""
  goal = gap_goal(env)
  sensor = env.scene[FEET_CONTACT_SENSOR]
  history = sensor.data.force_history
  assert history is not None
  _, supported = _far_platform_support(env, goal)
  first_contact = sensor.compute_first_contact(dt=env.step_dt) & supported
  impact = history.norm(dim=-1).amax(dim=2)
  peak = torch.where(first_contact, impact, 0.0).amax(dim=1)
  torch.maximum(goal.peak_landing_force, peak, out=goal.peak_landing_force)
  return goal.peak_landing_force
