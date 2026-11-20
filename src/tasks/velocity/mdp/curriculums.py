from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict, cast

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .velocity_command import UniformVelocityCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from .terrain_progress import TerrainProgress

_DEFAULT_SCENE_CFG = SceneEntityCfg("robot")


class VelocityStage(TypedDict):
  step: int
  lin_vel_x: tuple[float, float] | None
  lin_vel_y: tuple[float, float] | None
  ang_vel_z: tuple[float, float] | None


class RewardWeightStage(TypedDict):
  step: int
  weight: float


def terrain_levels_vel(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
  promotion_ratio: float = 0.8,
  promotion_distance_range: tuple[float, float] = (1.5, 4.0),
  demotion_ratio: float = 0.5,
  fixed_level: int | None = None,
  diagnostics: bool = False,
) -> torch.Tensor:
  """Adapt distance thresholds to executed commands; failures never promote.

  Requires the TerrainProgress metrics term to sample commands before reset.
  """
  asset: Entity = env.scene[asset_cfg.name]

  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  progress: TerrainProgress = env._terrain_progress
  assert progress.command_name == command_name
  assert progress.robot is asset
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  reset_ids = env_ids
  # Only evaluate completed episodes, never initial/manual resets.
  env_ids = env_ids[
    (env.episode_length_buf[env_ids] > 0)
    & env.termination_manager.dones[env_ids]
  ]
  distance = torch.linalg.vector_norm(
    progress.position[env_ids, :2] - progress.spawn_pos[env_ids, :2], dim=1
  )
  expected = progress.expected_distance[env_ids]
  moving = expected > 1e-6
  failed = env.termination_manager.terminated[env_ids]
  completed = env.termination_manager.time_outs[env_ids] & ~failed
  threshold = (expected * promotion_ratio).clamp(*promotion_distance_range)
  move_up = completed & moving & (distance > threshold)
  move_down = failed | (moving & (distance < expected * demotion_ratio) & ~move_up)

  if diagnostics and env_ids.numel():
    levels = terrain.terrain_levels[env_ids]
    env.extras["log"]["CurriculumDiagnostics/episode_count"] = env_ids.numel()
    env.extras["log"]["CurriculumDiagnostics/ended_level"] = levels.float().mean()
    env.extras["log"]["CurriculumDiagnostics/promotion_eligible"] = move_up.float().mean()
    env.extras["log"]["CurriculumDiagnostics/demotion_eligible"] = move_down.float().mean()
    env.extras["log"]["CurriculumDiagnostics/failure_rate"] = failed.float().mean()
    env.extras["log"]["CurriculumDiagnostics/top_row_promotion"] = (
      move_up & (levels == terrain.max_terrain_level - 1)
    ).float().mean()
    env.extras["log"]["CurriculumDiagnostics/progress_ratio"] = (
      distance / expected.clamp_min(1e-6)
    ).masked_fill(~moving, 0.0).mean()

  if fixed_level is not None:
    assert terrain.terrain_origins is not None and terrain.env_origins is not None
    terrain.terrain_levels[reset_ids] = fixed_level
    terrain.env_origins[reset_ids] = terrain.terrain_origins[fixed_level, terrain.terrain_types[reset_ids]]
  elif env_ids.numel():
    terrain.update_env_origins(env_ids, move_up, move_down)
  return terrain.terrain_levels.float().mean()


def commands_vel(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  velocity_stages: list[VelocityStage],
) -> dict[str, torch.Tensor]:
  del env_ids  # Unused.
  command_term = env.command_manager.get_term(command_name)
  assert command_term is not None
  cfg = cast(UniformVelocityCommandCfg, command_term.cfg)
  for stage in velocity_stages:
    if env.common_step_counter > stage["step"]:
      if "lin_vel_x" in stage and stage["lin_vel_x"] is not None:
        cfg.ranges.lin_vel_x = stage["lin_vel_x"]
      if "lin_vel_y" in stage and stage["lin_vel_y"] is not None:
        cfg.ranges.lin_vel_y = stage["lin_vel_y"]
      if "ang_vel_z" in stage and stage["ang_vel_z"] is not None:
        cfg.ranges.ang_vel_z = stage["ang_vel_z"]
  return {
    # "lin_vel_x_min": torch.tensor(cfg.ranges.lin_vel_x[0]),
    # "lin_vel_x_max": torch.tensor(cfg.ranges.lin_vel_x[1]),
    # "lin_vel_y_min": torch.tensor(cfg.ranges.lin_vel_y[0]),
    # "lin_vel_y_max": torch.tensor(cfg.ranges.lin_vel_y[1]),
    # "ang_vel_z_min": torch.tensor(cfg.ranges.ang_vel_z[0]),
    # "ang_vel_z_max": torch.tensor(cfg.ranges.ang_vel_z[1]),
  }


def reward_weight(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  reward_name: str,
  weight_stages: list[RewardWeightStage],
) -> torch.Tensor:
  """Update a reward term's weight based on training step stages."""
  del env_ids  # Unused.
  reward_term_cfg = env.reward_manager.get_term_cfg(reward_name)
  for stage in weight_stages:
    if env.common_step_counter > stage["step"]:
      reward_term_cfg.weight = stage["weight"]
  return torch.tensor([reward_term_cfg.weight])
