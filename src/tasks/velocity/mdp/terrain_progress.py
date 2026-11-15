"""Track actual spawn positions and integrate episode velocity commands."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.metrics_manager import MetricsTermCfg


class TerrainProgress:
  """Account for each executed step before command resampling and reset.

  MetricsManager.compute runs before CurriculumManager.compute; metrics reset
  runs after reset events. This includes the terminal step and captures the
  randomized spawn without depending on stale forward-kinematics buffers.
  """

  def __init__(self, cfg: MetricsTermCfg, env: ManagerBasedRlEnv):
    self.command_name = cfg.params.get("command_name", "twist")
    self.robot = env.scene[cfg.params.get("entity_name", "robot")]
    self.spawn_pos = torch.zeros(env.num_envs, 3, device=env.device)
    self.expected_distance = torch.zeros(env.num_envs, device=env.device)
    env._terrain_progress = self

  @property
  def position(self) -> torch.Tensor:
    # qpos is current immediately after reset_root_state_uniform; xpos is not.
    data = self.robot.data
    return data.data.qpos[:, data.indexing.free_joint_q_adr[:3]]

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self.spawn_pos[env_ids] = self.position[env_ids]
    self.expected_distance[env_ids] = 0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    entity_name: str = "robot",
  ) -> torch.Tensor:
    del entity_name
    command = env.command_manager.get_command(command_name)
    assert command is not None
    speed = torch.linalg.vector_norm(command[:, :2], dim=1)
    self.expected_distance += speed * env.step_dt
    return speed
