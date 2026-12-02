"""Gap Teacher environment terms from Extreme Parkour d2ffe27, adapted for MJLab.

Upstream attribution and terms are in docs/third_party/Extreme-Parkour-LICENSE.txt.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from mjlab.managers import CommandTermCfg

from src.terrains.extreme_parkour_gap import (
  BORDER, HORIZONTAL_SCALE, LEVELS, NUM_GAPS, NUM_GOALS, TILE_SIZE, VERTICAL_SCALE,
  read_gap_grid, x_edge_mask,
)

from ..mdp import (
  CRITIC_HISTORY_PROPRIO, CRITIC_OBS_DIM, FEET, FOOT_GEOMS, HISTORY, OBS_DIM,
  PRIVILEGED, REWARD_WEIGHTS, SCAN, ParkourCommand,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer

@dataclass(kw_only=True)
class GapCommandCfg(CommandTermCfg):
  resampling_time_range: tuple[float, float] = (6.0, 6.0)
  speed_range: tuple[float, float] = (0.3, 0.8)
  fixed_terrain_level: int | None = None

  def build(self, env: ManagerBasedRlEnv) -> GapCommand:
    return GapCommand(self, env)


class GapCommand(ParkourCommand):
  """Commands, waypoint progression, and quantities shared by the RL terms."""

  cfg: GapCommandCfg

  def __init__(self, cfg: GapCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot = env.scene["robot"]
    self.terrain = env.scene.terrain
    assert self.terrain is not None and self.terrain.terrain_origins is not None
    rows, columns = self.terrain.terrain_origins.shape[:2]
    compact_level = cfg.fixed_terrain_level if rows == 1 else None
    self._terrain_level_offset = compact_level or 0
    raw, goals, gaps = read_gap_grid(env.sim.mj_model, columns, fixed_level=compact_level)
    self.heights = torch.as_tensor(raw, device=self.device)
    self.edge_mask = torch.as_tensor(x_edge_mask(raw), device=self.device)
    self.goals = torch.as_tensor(goals, device=self.device)
    self.gaps = torch.as_tensor(gaps, device=self.device)
    self.env_index = torch.arange(self.num_envs, device=self.device)
    self.terrain.terrain_types[:] = self.env_index * columns // self.num_envs
    if cfg.fixed_terrain_level is not None:
      self.terrain.terrain_levels.fill_(cfg.fixed_terrain_level - self._terrain_level_offset)
    self.terrain.env_origins[:] = self.terrain.terrain_origins[
      self.terrain.terrain_levels, self.terrain.terrain_types
    ]
    self.grid_offset = (
      torch.tensor((BORDER + 1.0, BORDER + 2.0), device=self.device)
      - self.terrain.terrain_origins[0, 0, :2]
    )
    self._command = torch.zeros((self.num_envs, 4), device=self.device)
    self.goal_index = torch.zeros_like(self.env_index)
    self.goal_timer = torch.zeros_like(self.env_index)
    self.gaps_crossed = torch.zeros_like(self.env_index)
    self.episode_stats = torch.zeros((LEVELS, NUM_GAPS + 3), dtype=torch.long, device=self.device)
    self.gap_numbers = torch.arange(1, NUM_GAPS + 1, device=self.device)
    self.far_foot_contacts = torch.zeros((self.num_envs, 4), dtype=torch.bool, device=self.device)
    self.attempted_step = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.target = torch.zeros((self.num_envs, 2), device=self.device)
    self.target_yaw = torch.zeros_like(self.target)
    self.delta_yaw = torch.zeros_like(self.target)
    self.scan = torch.zeros((self.num_envs, SCAN), device=self.device)
    # Keep the projected gravity beside each critic frame so both histories share reset and update timing.
    self.history = torch.zeros((self.num_envs, HISTORY, CRITIC_HISTORY_PROPRIO + 3), device=self.device)
    self.observation = torch.zeros((self.num_envs, CRITIC_OBS_DIM), device=self.device)
    self.actor_observation = torch.zeros((self.num_envs, OBS_DIM), device=self.device)
    self.privileged = torch.zeros((self.num_envs, PRIVILEGED), device=self.device)
    self.last_joint_vel = torch.zeros((self.num_envs, 12), device=self.device)
    self.last_torques = torch.zeros_like(self.last_joint_vel)
    self.torques = torch.zeros_like(self.last_torques)
    self.previous_contacts = torch.zeros_like(self.far_foot_contacts)
    self.contacts = torch.zeros_like(self.far_foot_contacts)
    self.rpy = torch.zeros((self.num_envs, 3), device=self.device)
    self.lin_vel_b = torch.zeros_like(self.rpy)
    self.ang_vel_b = torch.zeros_like(self.rpy)
    self.velocity_w = torch.zeros_like(self.rpy)
    self.foot_sensor = env.scene["parkour_feet"]
    self.collision_sensor = env.scene["parkour_body"]
    self.site_ids = self.robot.find_sites(FEET, preserve_order=True)[0]
    self.foot_channels = self._channels(self.foot_sensor.primary_names, FOOT_GEOMS)
    self.collision_groups = self._collision_groups(self.collision_sensor.primary_names)
    self.foot_forces = torch.zeros((self.num_envs, 4, 3), device=self.device)
    x = torch.tensor((-0.45, -0.30, -0.15, 0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.05, 1.20), device=self.device)
    y = torch.tensor((-0.75, -0.60, -0.45, -0.30, -0.15, 0, 0.15, 0.30, 0.45, 0.60, 0.75), device=self.device)
    self.scan_x, self.scan_y = (a.flatten() for a in torch.meshgrid(x, y, indexing="ij"))
    self.qadr = self.robot.data.indexing.free_joint_q_adr
    self.vadr = self.robot.data.indexing.free_joint_v_adr

  @property
  def terrain_levels(self) -> torch.Tensor:
    """Difficulty levels, independent of the terrain grid row indices."""
    levels = self.terrain.terrain_levels
    return levels + self._terrain_level_offset if self._terrain_level_offset else levels

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    self._command[env_ids, 0] = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.speed_range)
    self._command[env_ids, 3] = torch.empty(len(env_ids), device=self.device).uniform_(-1.6, 1.6)

  def _targets(self, env_ids: torch.Tensor) -> torch.Tensor:
    level, column = self._course_index(env_ids)
    indices = self.goal_index[env_ids, None] + torch.arange(2, device=self.device)
    return self.goals[level[:, None], column[:, None], indices.clamp(max=NUM_GOALS - 1)]

  def reset(self, env_ids: torch.Tensor) -> dict[str, float]:
    result = super().reset(env_ids)
    self.goal_index[env_ids] = 0
    self.goal_timer[env_ids] = 0
    self.gaps_crossed[env_ids] = 0
    self.far_foot_contacts[env_ids] = False
    self.previous_contacts[env_ids] = False
    self.contacts[env_ids] = False
    self.history[env_ids] = 0
    self.torques[env_ids] = 0
    self.last_torques[env_ids] = 0
    self.attempted_step[env_ids] = False
    return result

  def advance(self) -> None:
    """Sample each transition once, before terminations, rewards, and reset."""
    env = self._env
    self._root_state()
    # Native position actuator ctrl stores a position target. Snapshot the
    # delivered joint torque from the last physics substep, before reset.
    self.last_torques.copy_(self.torques)
    self.torques.copy_(self.robot.data.qfrc_actuator)
    pos = self.pos
    targets = self._targets(self.env_index) - pos[:, None, :2]
    # On an index change upstream still uses the prior target for this transition.
    switch = self.goal_timer > 0.1 / env.step_dt
    self.goal_index += switch.long()
    self.goal_timer[switch] = 0
    self.goal_timer += (targets[:, 0].norm(dim=-1) < 0.2).long()
    self.target[:] = targets[:, 0]
    self.target_yaw[:] = torch.atan2(targets[..., 1], targets[..., 0])
    resample = (env.episode_length_buf % round(6.0 / env.step_dt) == 0).nonzero().flatten()
    self._resample_command(resample)
    yaw_error = (self._command[:, 3] - self.rpy[:, 2] + torch.pi) % (2 * torch.pi) - torch.pi
    yaw_rate = (0.8 * yaw_error).clamp(-1.0, 1.0)
    self._command[:, 2] = yaw_rate * (yaw_rate.abs() > 0.4)
    self.foot_forces[:] = self.foot_sensor.data.force[:, self.foot_channels]
    contact = self.foot_forces.norm(dim=-1) > 2.0
    self.contacts[:] = contact | self.previous_contacts
    self.previous_contacts[:] = contact
    self._track_crossings(pos, contact)
    self.attempted_step.fill_(True)

  def _track_crossings(self, pos: torch.Tensor, contact: torch.Tensor) -> None:
    """Evaluation only. Require far-bank contact from each foot in sequence."""
    level, column = self._course_index(self.env_index)
    active = self.gaps_crossed < NUM_GAPS
    current = self.gaps_crossed.clamp(max=NUM_GAPS - 1)
    far = self.gaps[level, column, current, 1]
    origin = self.terrain.env_origins
    upper_x = torch.where(
      current < NUM_GAPS - 1,
      self.gaps[level, column, (current + 1).clamp(max=NUM_GAPS - 1), 0],
      origin[:, 0] + TILE_SIZE[0] - 1.0,
    )
    feet = self.robot.data.site_pos_w[:, self.site_ids]
    inside_lane = (feet[..., 1] - origin[:, 1:2]).abs() < TILE_SIZE[1] / 2 - 0.10
    landing = (feet[..., 0] >= far[:, None]) & (feet[..., 0] < upper_x[:, None])
    landing &= inside_lane & (feet[..., 2] >= -0.10)
    self.far_foot_contacts |= contact & landing & active[:, None]
    complete = active & (pos[:, 0] >= far) & (pos[:, 2] > 0) & self.far_foot_contacts.all(dim=1)
    self.gaps_crossed += complete.long()
    self.far_foot_contacts[complete] = False

  def _measure_heights(self, env_ids: torch.Tensor, quat: torch.Tensor, pos: torch.Tensor) -> None:
    # Upstream projects the quaternion onto its w/z components for scandots.
    w, z = quat[env_ids, 0], quat[env_ids, 3]
    norm = (w.square() + z.square()).clamp_min(1.0e-12)
    cos = ((w.square() - z.square()) / norm)[:, None]
    sin = (2 * w * z / norm)[:, None]
    x = pos[env_ids, 0:1] + cos * self.scan_x - sin * self.scan_y
    y = pos[env_ids, 1:2] + sin * self.scan_x + cos * self.scan_y
    ix = ((x + self.grid_offset[0]) / HORIZONTAL_SCALE).long().clamp(0, self.heights.shape[0] - 2)
    iy = ((y + self.grid_offset[1]) / HORIZONTAL_SCALE).long().clamp(0, self.heights.shape[1] - 2)
    self.scan[env_ids] = torch.minimum(
      torch.minimum(self.heights[ix, iy], self.heights[ix + 1, iy]), self.heights[ix, iy + 1]
    ) * VERTICAL_SCALE

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    ids = torch.tensor(list(visualizer.get_env_indices(self.num_envs)), dtype=torch.long, device=self.device)
    level, column = self._course_index(ids)
    xy = self.goals[level, column]
    z = torch.full_like(xy[..., :1], 0.08)
    centers = torch.cat((xy, z), dim=-1).reshape(-1, 3).cpu().numpy()
    for center in centers:
      visualizer.add_sphere(center, radius=0.04, color=(1.0, 0.27, 0.12, 1.0))


def state(env: ManagerBasedRlEnv) -> GapCommand:
  return cast(GapCommand, env.command_manager.get_term("parkour"))


def pose_termination(env: ManagerBasedRlEnv) -> torch.Tensor:
  gap = state(env)
  gap.advance()
  return (gap.rpy[:, :2].abs() > 1.5).any(dim=1) | (gap.pos[:, 2] < -0.25)


def course_timeout(env: ManagerBasedRlEnv) -> torch.Tensor:
  return (env.episode_length_buf > env.max_episode_length) | (state(env).goal_index >= NUM_GOALS)


def reward_terms(gap: GapCommand) -> dict[str, torch.Tensor]:
  feet = gap.robot.data.site_pos_w[:, gap.site_ids, :2]
  cells = ((feet + gap.grid_offset) / HORIZONTAL_SCALE).round().long()
  edge = gap.edge_mask[
    cells[..., 0].clamp(0, gap.edge_mask.shape[0] - 1),
    cells[..., 1].clamp(0, gap.edge_mask.shape[1] - 1),
  ]
  direction = gap.target / (gap.target.norm(dim=1, keepdim=True) + 1.0e-5)
  speed = gap.command[:, 0]
  projected_speed = (gap.velocity_w[:, :2] * direction).sum(dim=1)
  data = gap.robot.data
  joints = gap.action_term.target_ids
  dof_error = (data.joint_pos[:, joints] - data.default_joint_pos[:, joints]).square()
  force_by_body = gap.collision_groups.T @ gap.collision_sensor.data.force
  torques = gap.torques
  actions = gap._env.action_manager
  return {
    "tracking_goal_vel": torch.minimum(projected_speed, speed) / (speed + 1.0e-5),
    "tracking_yaw": (-(gap.target_yaw[:, 0] - gap.rpy[:, 2]).abs()).exp(),
    "lin_vel_z": 0.5 * gap.lin_vel_b[:, 2].square(),
    "ang_vel_xy": gap.ang_vel_b[:, :2].square().sum(dim=1),
    "orientation": torch.zeros_like(speed),  # Enabled only on upstream terrain 17.
    "dof_acc": ((gap.last_joint_vel - gap.robot.data.joint_vel) / gap._env.step_dt).square().sum(dim=1),
    "collision": (force_by_body.norm(dim=-1) > 0.1).sum(dim=1),
    "action_rate": (actions.action - actions.prev_action).norm(dim=1),
    "delta_torques": (torques - gap.last_torques).square().sum(dim=1),
    "torques": torques.square().sum(dim=1),
    "hip_pos": dof_error[:, ::3].sum(dim=1),
    "dof_error": dof_error.sum(dim=1),
    "feet_stumble": (gap.foot_forces[..., :2].norm(dim=-1) > 4 * gap.foot_forces[..., 2].abs()).any(dim=1),
    "feet_edge": (gap.terrain_levels > 3) * (gap.contacts & edge).sum(dim=1),
  }


def total_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
  terms = reward_terms(state(env))
  # Upstream sums terms after multiplying by dt, then clips the aggregate.
  total = sum(terms[key] * (REWARD_WEIGHTS[key] * env.step_dt) for key in sorted(REWARD_WEIGHTS))
  torch._assert_async(torch.isfinite(total).all(), "Non-finite Extreme Parkour reward")
  return total.clamp_min(0.0)


def terrain_curriculum(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor, update_levels: bool = True
) -> dict[str, float]:
  gap = state(env)
  terrain = gap.terrain
  done = env.termination_manager.dones[env_ids] & gap.attempted_step[env_ids]
  env_ids = env_ids[done]
  previous_level = gap.terrain_levels[env_ids]
  travel = (gap.pos[env_ids, :2] - terrain.env_origins[env_ids, :2]).norm(dim=1)
  expected = gap.command[env_ids, 0] * env.cfg.episode_length_s
  up, down = travel > 0.8 * expected, travel < 0.4 * expected
  if update_levels and gap.cfg.fixed_terrain_level is None:
    terrain.update_env_origins(env_ids, up, down)
  completed = gap.gaps_crossed[env_ids]
  official_finish = (gap.goal_index[env_ids] >= NUM_GOALS).long()
  stats = torch.cat((
    torch.stack((torch.ones_like(completed), completed, official_finish), dim=1),
    (completed[:, None] >= gap.gap_numbers).long(),
  ), dim=1)
  gap.episode_stats.index_add_(0, previous_level, stats)
  totals = torch.stack((gap.terrain_levels.float().mean(), up.sum(), down.sum())).cpu().tolist()
  log = dict(zip(("mean_level", "promoted", "demoted"), totals, strict=True))
  for level, row in enumerate(gap.episode_stats.cpu().tolist()):
    episodes, crossed, _, *passed = row
    log[f"L{level}/success_rate"] = passed[-1] / max(episodes, 1)
    log[f"L{level}/mean_consecutive_gaps"] = crossed / max(episodes, 1)
    log[f"L{level}/episode_count"] = episodes
  return log
