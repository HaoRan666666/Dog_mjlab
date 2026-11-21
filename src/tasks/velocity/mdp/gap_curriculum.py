"""Per-environment, non-overlapping ten-episode difficulty windows."""

import torch

from .gap_navigation import success_flag

GAP_CURRICULUM_TERM = "gap_levels"
WINDOW_SIZE = 10


class GapTerrainCurriculum:
  def __init__(self, cfg, env):
    self.terrain = env.scene.terrain
    assert self.terrain is not None
    self.episodes = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    self.successes = torch.zeros_like(self.episodes)

  def __call__(self, env, env_ids):
    if isinstance(env_ids, slice):
      env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    # MJLab calls CurriculumManager before reset events and before clearing the
    # episode length. Manual resets of an ongoing episode do not count.
    done = (env.episode_length_buf[env_ids] > 0) & env.termination_manager.dones[env_ids]
    completed = env_ids[done]
    self.episodes[completed] += 1
    self.successes[completed] += success_flag(env)[completed]
    evaluated = completed[self.episodes[completed] == WINDOW_SIZE]

    if evaluated.numel():
      levels = self.terrain.terrain_levels[evaluated]
      successes = self.successes[evaluated]
      # Avoid MJLab's normal wrap-to-random behavior at the highest level.
      promote = (successes >= 8) & (levels < self.terrain.max_terrain_level - 1)
      demote = (successes <= 4) & (levels > 0)
      self.terrain.update_env_origins(evaluated, promote, demote)
      self.successes[evaluated] = 0
      self.episodes[evaluated] = 0
    return {
      "mean_level": self.terrain.terrain_levels.float().mean(),
      "evaluated": evaluated.numel(),
    }
