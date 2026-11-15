"""CPU regressions for curriculum decisions and pre-reset episode accounting."""

import unittest
from types import SimpleNamespace

import torch

from mjlab.managers.metrics_manager import MetricsTermCfg
from src.tasks.velocity.mdp.curriculums import terrain_levels_vel
from src.tasks.velocity.mdp.terrain_progress import TerrainProgress
from src.terrains.stairs import stairs_terrain_cfg


class Scene(dict):
  pass


def make_env(n=1):
  generator = stairs_terrain_cfg()
  generator.curriculum = True
  data = SimpleNamespace(
    data=SimpleNamespace(qpos=torch.zeros(n, 7)),
    indexing=SimpleNamespace(free_joint_q_adr=torch.arange(7)),
  )
  robot = SimpleNamespace(data=data)
  terrain = SimpleNamespace(
    cfg=SimpleNamespace(terrain_generator=generator),
    terrain_levels=torch.ones(n, dtype=torch.long),
    terrain_types=torch.full((n,), 3, dtype=torch.long),
  )
  def update(ids, up, down):
    terrain.last_update = (ids.clone(), up.clone(), down.clone())
    terrain.terrain_levels[ids] += up.long() - down.long()
  terrain.update_env_origins = update
  scene = Scene(robot=robot)
  scene.terrain = terrain
  scene.env_origins = torch.zeros(n, 3)
  command = torch.zeros(n, 3)
  env = SimpleNamespace(
    num_envs=n, device="cpu", step_dt=0.1, scene=scene,
    command_manager=SimpleNamespace(get_command=lambda name: command),
    episode_length_buf=torch.zeros(n, dtype=torch.long),
    termination_manager=SimpleNamespace(
      terminated=torch.zeros(n, dtype=torch.bool),
      time_outs=torch.zeros(n, dtype=torch.bool),
      dones=torch.zeros(n, dtype=torch.bool)),
  )
  tracker = TerrainProgress(MetricsTermCfg(func=TerrainProgress), env)
  tracker.reset()
  return env, tracker, command


def finish(env, **kwargs):
  env.episode_length_buf[:] = 80
  env.termination_manager.dones[:] = True
  env.termination_manager.time_outs[:] = True
  return terrain_levels_vel(env, torch.arange(env.num_envs), "twist", **kwargs)


class CurriculumTests(unittest.TestCase):
  def test_equality_holds_level(self):
    env, tracker, _ = make_env(2)
    tracker.expected_distance[:] = 5
    env.scene['robot'].data.data.qpos[:, 0] = torch.tensor([4., 2.5])
    finish(env)
    self.assertFalse(env.scene.terrain.last_update[1].any())
    self.assertFalse(env.scene.terrain.last_update[2].any())

  def test_speed_thresholds_and_strict_boundary(self):
    env, tracker, command = make_env(8)
    speeds = torch.tensor([.2, .4, .6, .8]).repeat_interleave(2)
    command[:, 0] = speeds
    for _ in range(80):
      tracker(env)
    torch.testing.assert_close(tracker.expected_distance, speeds * 8)
    thresholds = torch.tensor([1.5, 2.56, 3.84, 4.]).repeat_interleave(2)
    env.scene['robot'].data.data.qpos[:, 0] = thresholds + torch.tensor([-.001, .001] * 4)
    finish(env)
    self.assertEqual(env.scene.terrain.last_update[1].tolist(), [False, True] * 4)

  def test_fall_beats_distance_and_timeout(self):
    env, tracker, _ = make_env(2)
    tracker.expected_distance[:] = 3.2
    env.scene['robot'].data.data.qpos[:, 0] = 5
    env.termination_manager.terminated[0] = True
    finish(env)
    self.assertEqual(env.scene.terrain.last_update[1].tolist(), [False, True])
    self.assertEqual(env.scene.terrain.last_update[2].tolist(), [True, False])

  def test_stationary_and_rotation_only(self):
    env, tracker, command = make_env(2)
    command[:, 2] = 1
    tracker(env)
    env.scene['robot'].data.data.qpos[:, 0] = 10
    env.termination_manager.terminated[1] = True
    finish(env)
    self.assertEqual(env.scene.terrain.last_update[1].tolist(), [False, False])
    self.assertEqual(env.scene.terrain.last_update[2].tolist(), [False, True])

  def test_spawn_offset_and_shortfall(self):
    env, tracker, _ = make_env(2)
    env.scene['robot'].data.data.qpos[:, 0] = .5
    tracker.reset()
    tracker.expected_distance[:] = 1.6
    env.scene['robot'].data.data.qpos[:, 0] = torch.tensor([1.8, 1.2])
    finish(env)
    self.assertEqual(env.scene.terrain.last_update[1].tolist(), [False, False])
    self.assertEqual(env.scene.terrain.last_update[2].tolist(), [False, True])

  def test_changing_commands_and_partial_reset(self):
    env, tracker, command = make_env(2)
    command[:, 0] = .2
    for _ in range(40):
      tracker(env)
    command[:, 0] = .8
    for _ in range(40):
      tracker(env)
    torch.testing.assert_close(tracker.expected_distance, torch.full((2,), 4.))
    env.scene['robot'].data.data.qpos[0, 0] = 12
    tracker.reset(torch.tensor([0]))
    torch.testing.assert_close(tracker.expected_distance, torch.tensor([0., 4.]))
    self.assertEqual(tracker.spawn_pos[0, 0], 12)

  def test_initial_and_manual_resets_do_not_change_level(self):
    env, tracker, _ = make_env()
    tracker.expected_distance[:] = 10
    terrain_levels_vel(env, None, 'twist')
    self.assertFalse(hasattr(env.scene.terrain, 'last_update'))
    env.episode_length_buf[:] = 10
    terrain_levels_vel(env, None, 'twist')
    self.assertFalse(hasattr(env.scene.terrain, 'last_update'))



if __name__ == '__main__':
  unittest.main()
