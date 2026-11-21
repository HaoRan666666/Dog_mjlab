from types import SimpleNamespace as NS
import unittest

import torch

from mjlab.terrains.terrain_entity import TerrainEntity

from src.tasks.velocity.mdp.gap_curriculum import GapTerrainCurriculum
from src.tasks.velocity.mdp.gap_navigation import SUCCESS_TERM


class GapCurriculumTest(unittest.TestCase):
  def setUp(self):
    levels = torch.tensor([5, 5, 5, 5, 0, 9, 3, 3])
    origins = torch.zeros(10, 1, 3)
    origins[:, 0, 0] = torch.arange(10)
    terrain = NS(
      terrain_levels=levels, terrain_types=torch.zeros_like(levels),
      terrain_origins=origins, env_origins=origins[levels, 0].clone(), max_terrain_level=10,
    )
    terrain.update_env_origins = lambda *args: TerrainEntity.update_env_origins(terrain, *args)
    self.episode_success = torch.zeros(8, dtype=torch.bool)
    self.episode_done = torch.ones(8, dtype=torch.bool)
    self.env = NS(
      num_envs=8, device="cpu", scene=NS(terrain=terrain), episode_length_buf=torch.ones(8),
      termination_manager=NS(
        active_terms=[SUCCESS_TERM], get_term=lambda _: self.episode_success,
        dones=self.episode_done,
      ),
    )
    self.curriculum = GapTerrainCurriculum(None, self.env)

  def test_windows_are_independent_and_boundaries_inclusive(self):
    wins = torch.tensor([8, 4, 5, 7, 0, 10, 9, 10])
    for i in range(10):
      self.episode_success[:] = i < wins
      self.episode_done[6] = i != 2  # Manual reset of an unfinished episode.
      self.env.episode_length_buf[7] = int(i != 3)  # Ignore a zero-step reset.
      self.curriculum(self.env, torch.arange(8))
      if i < 9:
        self.assertEqual(self.env.scene.terrain.terrain_levels.tolist(), [5, 5, 5, 5, 0, 9, 3, 3])
    self.assertEqual(self.env.scene.terrain.terrain_levels.tolist(), [6, 4, 5, 5, 0, 9, 3, 3])
    self.assertEqual(self.curriculum.episodes.tolist(), [0, 0, 0, 0, 0, 0, 9, 9])
    self.assertEqual(self.curriculum.successes[:6].tolist(), [0] * 6)
    self.assertEqual(self.env.scene.terrain.env_origins[:, 0].tolist(), [6, 4, 5, 5, 0, 9, 3, 3])

    # Only the resetting environment counts a tenth episode.
    self.episode_success[:] = False
    self.curriculum(self.env, torch.tensor([6]))
    self.assertEqual(self.env.scene.terrain.terrain_levels.tolist(), [6, 4, 5, 5, 0, 9, 4, 3])
    self.assertEqual(self.curriculum.episodes.tolist(), [0, 0, 0, 0, 0, 0, 0, 9])
    for _ in range(9):
      self.curriculum(self.env, torch.tensor([6]))
    self.assertEqual(self.env.scene.terrain.terrain_levels[6].item(), 4)
    self.curriculum(self.env, torch.tensor([6]))
    self.assertEqual(self.env.scene.terrain.terrain_levels[6].item(), 3)


if __name__ == "__main__":
  unittest.main()
