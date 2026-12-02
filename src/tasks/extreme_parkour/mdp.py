"""Phase-1 environment terms from Extreme Parkour d2ffe27, adapted for MJLab.

Upstream attribution and terms are in docs/third_party/Extreme-Parkour-LICENSE.txt.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, cast

import torch
from mjlab.envs.mdp.actions import JointPositionAction
from mjlab.managers import CommandTerm
from mjlab.managers.event_manager import requires_model_fields
from mjlab.utils.lab_api.math import euler_xyz_from_quat, quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

FEET = ("FL", "FR", "RL", "RR")
FOOT_GEOMS = tuple(f"{leg}_foot_collision" for leg in FEET)
BASE_GEOMS = tuple(f"base{index}_collision" for index in range(1, 6))
NONFOOT_GEOMS = (*BASE_GEOMS, ".*_thigh_collision", ".*_calf[12]_collision")
PROPRIO = 45
HEADING_START = 6
HEADING_END = 8
SCAN = 132
EXPLICIT = 3
PRIVILEGED = 4
HISTORY = 10
HISTORY_PROPRIO = PROPRIO - (HEADING_END - HEADING_START)
OBS_DIM = PROPRIO + SCAN + EXPLICIT + PRIVILEGED + HISTORY * HISTORY_PROPRIO
CRITIC_PROPRIO = 48
CRITIC_HEADING_START = 5
CRITIC_HEADING_END = 7
CRITIC_HISTORY_PROPRIO = CRITIC_PROPRIO - (CRITIC_HEADING_END - CRITIC_HEADING_START)
CRITIC_HISTORY_START = CRITIC_PROPRIO + SCAN + EXPLICIT + PRIVILEGED
CRITIC_OBS_DIM = CRITIC_HISTORY_START + HISTORY * CRITIC_HISTORY_PROPRIO


class ParkourCommand(CommandTerm):
  """Robot state access and observations shared by both parkour courses."""

  @staticmethod
  def _channels(names: list[str], order: tuple[str, ...]) -> list[int]:
    names = [name.split("/")[-1] for name in names]
    return [names.index(name) for name in order]

  def _collision_groups(self, names: list[str]) -> torch.Tensor:
    # Isaac reports net force per body. Sum the Go2 base and calf geoms first.
    groups = [BASE_GEOMS]
    groups.extend((f"{leg}_thigh_collision",) for leg in FEET)
    groups.extend((f"{leg}_calf1_collision", f"{leg}_calf2_collision") for leg in FEET)
    membership = torch.zeros((len(names), len(groups)), device=self.device)
    for index, group in enumerate(groups):
      membership[self._channels(names, group), index] = 1.0
    return membership

  @property
  def command(self) -> torch.Tensor:
    return self._command

  @property
  def pos(self) -> torch.Tensor:
    return self.robot.data.data.qpos[:, self.qadr[:3]]

  @property
  def action_term(self) -> JointPositionAction:
    return cast(JointPositionAction, self._env.action_manager.get_term("joint_pos"))

  def _update_metrics(self) -> None:
    pass

  def _update_command(self) -> None:
    pass

  def _course_index(self, env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return self.terrain.terrain_levels[env_ids], self.terrain.terrain_types[env_ids]

  def _root_state(self) -> torch.Tensor:
    data = self.robot.data.data
    quat = data.qpos[:, self.qadr[3:]]
    vel = data.qvel[:, self.vadr]
    self.rpy[:] = torch.stack(euler_xyz_from_quat(quat), dim=1)
    self.velocity_w[:] = vel[:, :3]
    self.lin_vel_b[:] = quat_apply_inverse(quat, vel[:, :3])
    # MuJoCo free-joint angular velocity is in the local frame.
    self.ang_vel_b[:] = vel[:, 3:]
    return quat

  def compute(self, dt: float) -> None:
    """Refresh the policy observation after MJLab finishes any resets."""
    env = self._env
    reset_ids = (~self.attempted_step).nonzero().flatten()
    refreshed = self.env_index if dt > 0 and env.common_step_counter % 5 == 0 else reset_ids
    quat = self._root_state()
    pos = self.pos
    self._measure_heights(refreshed, quat, pos)
    self.delta_yaw[refreshed] = self.target_yaw[refreshed] - self.rpy[refreshed, 2:3]
    reset_targets = self._targets(reset_ids) - pos[reset_ids, None, :2]
    self.delta_yaw[reset_ids] = torch.atan2(reset_targets[..., 1], reset_targets[..., 0]) - self.rpy[reset_ids, 2:3]

    data = self.robot.data
    joints = self.action_term.target_ids
    speed = self._command[:, :1]
    prop = torch.cat((
      0.25 * self.ang_vel_b, self.rpy[:, :2], self.delta_yaw, speed,
      data.joint_pos[:, joints] - data.default_joint_pos[:, joints], 0.05 * data.joint_vel[:, joints],
      self.action_term.raw_action, self.contacts.float() - 0.5,
    ), dim=1)
    explicit = 2 * self.lin_vel_b
    scans = (pos[:, 2:3] - 0.30 - self.scan).clamp(-1.0, 1.0)
    shared = (scans, explicit, self.privileged)
    critic_history, gravity_history = self.history.split((CRITIC_HISTORY_PROPRIO, 3), dim=-1)
    observation = torch.cat((prop, *shared, critic_history.flatten(1)), dim=1).clamp(-100.0, 100.0)
    gravity = data.projected_gravity_b
    actor_history = torch.cat((
      critic_history[..., :3], gravity_history, critic_history[..., CRITIC_HEADING_START:-len(FEET)],
    ), dim=-1)
    actor_observation = torch.cat((
      prop[:, :3], gravity, prop[:, CRITIC_HEADING_START:-len(FEET)], *shared,
      actor_history.flatten(1),
    ), dim=1).clamp(-100.0, 100.0)
    # The legacy history slots masked both waypoint yaw values at every step.
    history_prop = torch.cat((prop[:, :CRITIC_HEADING_START], prop[:, CRITIC_HEADING_END:], gravity), dim=1)
    if dt == 0:
      self.observation = self.observation.index_copy(0, reset_ids, observation[reset_ids])
      self.actor_observation = self.actor_observation.index_copy(0, reset_ids, actor_observation[reset_ids])
      self.history[reset_ids] = history_prop[reset_ids, None]
      self.last_joint_vel[reset_ids] = data.joint_vel[reset_ids]
      return
    self.observation = observation
    self.actor_observation = actor_observation
    history = torch.cat((self.history[:, 1:], history_prop[:, None]), dim=1)
    self.history.copy_(torch.where((env.episode_length_buf <= 1)[:, None, None], history_prop[:, None], history))
    self.last_joint_vel[:] = data.joint_vel

  @abstractmethod
  def _targets(self, env_ids: torch.Tensor) -> torch.Tensor:
    """Read the current and next waypoints for the selected environments."""

  @abstractmethod
  def _measure_heights(self, env_ids: torch.Tensor, quat: torch.Tensor, pos: torch.Tensor) -> None:
    """Update the selected environments' terrain scan."""


def state(env: ManagerBasedRlEnv) -> ParkourCommand:
  return cast(ParkourCommand, env.command_manager.get_term("parkour"))


def teacher_observation(env: ManagerBasedRlEnv) -> torch.Tensor:
  return state(env).actor_observation


def critic_observation(env: ManagerBasedRlEnv) -> torch.Tensor:
  return state(env).observation


REWARD_WEIGHTS = {
  "tracking_goal_vel": 1.5, "tracking_yaw": 0.5, "lin_vel_z": -1.0,
  "ang_vel_xy": -0.05, "orientation": -1.0, "dof_acc": -2.5e-7,
  "collision": -10.0, "action_rate": -0.1, "delta_torques": -1.0e-7,
  "torques": -1.0e-5, "hip_pos": -0.5, "dof_error": -0.04,
  "feet_stumble": -1.0, "feet_edge": -1.0,
}


def contact_buffer_usage(env: ManagerBasedRlEnv) -> torch.Tensor:
  count = env.sim.data.nacon
  capacity = env.sim.wp_data.naconmax
  torch._assert_async((count <= capacity).all(), "Extreme Parkour contact buffer overflow")
  return (count / capacity).expand(env.num_envs)


def reset_joints(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> None:
  robot = state(env).robot
  default = robot.data.default_joint_pos[env_ids]
  pos = default + torch.empty_like(default).uniform_(0.0, 0.9)
  robot.write_joint_state_to_sim(pos, torch.zeros_like(pos), env_ids=env_ids)


@requires_model_fields("body_ipos", "geom_friction")
def record_dynamics(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
  """Read the dynamics observation after the stairs startup events run."""
  parkour = state(env)
  if env_ids is None:
    env_ids = parkour.env_index
  model = env.sim.model
  robot = parkour.robot
  base = robot.data.indexing.root_body_id
  nominal_com = torch.as_tensor(env.sim.mj_model.body_ipos[base], device=env.device, dtype=parkour.privileged.dtype)
  com_offset = model.body_ipos[env_ids, base] - nominal_com
  # The stairs friction event samples one coefficient for all four feet.
  foot_index = robot.find_geoms(FOOT_GEOMS[0])[0][0]
  foot_geom = robot.data.indexing.geom_ids[foot_index]
  friction = model.geom_friction[env_ids, foot_geom, :1]
  parkour.privileged[env_ids] = torch.cat((com_offset, friction), dim=1)


def __getattr__(name: str):
  # Archived environment YAML refers to the original Gap term paths.
  if name in (
    "GapCommand", "GapCommandCfg", "course_timeout", "pose_termination",
    "reward_terms", "terrain_curriculum", "total_reward",
  ):
    from .gap import mdp as gap_mdp

    return getattr(gap_mdp, name)
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
