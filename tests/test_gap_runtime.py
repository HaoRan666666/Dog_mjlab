"""CPU integration test of the actual Go2, camera, and contact sensors."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from mjlab.tasks.registry import load_env_cfg

from src.perception import make_env
from src.tasks.velocity.config.go2.gap_crossing_depth import GAP_TASK_ID
from src.tasks.velocity.mdp.gap_navigation import (
  BOTTOM_TERM, SUCCESS_TERM, gap_goal, nonfoot_ground_contact,
)
from src.terrains.gap import GAP_DEPTH, GAP_LEVEL_WIDTHS


class GapRuntimeTest(unittest.TestCase):
  def test_camera_floor_contact_and_stable_goal(self):
    cfg = load_env_cfg(GAP_TASK_ID, play=True)
    cfg.auto_reset = False
    cfg.depth_noise = False
    cfg.seed = 21
    cfg.scene.terrain.terrain_generator.seed = 33
    env = make_env(cfg, device="cpu")
    try:
      env.scene.terrain.terrain_levels.fill_(9)
      obs, _ = env.reset()
      self.assertEqual(obs["actor"].shape, (1, 135))
      self.assertEqual(obs["critic"].shape, (1, 777))
      self.assertEqual(obs["depth_image"].shape, (1, 2, 23, 44))
      self.assertEqual(obs["depth_image"].dtype, torch.uint8)
      goal = gap_goal(env)
      near = goal.edges_w[0, 0, 0].item()
      far = goal.far_edge[0].item()
      y = goal.edges_w[0, 0, 1].item()
      actions = torch.zeros(1, 12)

      def place(x, y, z, yaw=0.0):
        heading = torch.tensor(yaw / 2)
        pose = torch.tensor([[x, y, z, heading.cos(), 0.0, 0.0, heading.sin()]])
        goal.robot.write_root_link_pose_to_sim(pose)
        goal.robot.write_root_link_velocity_to_sim(torch.zeros(1, 6))
        env.scene.write_data_to_sim()
        env.sim.forward()

      place(near - 0.55, y, 0.32)
      env.sim.sense()
      env.depth_sensor.update(dt=0.0)
      rays = env.depth_sensor.data
      hits = rays.hit_pos_w[0, rays.distances[0] > 0]
      floor_hits = hits[torch.isclose(hits[:, 2], torch.tensor(-GAP_DEPTH), atol=1e-5)]
      self.assertTrue(len(floor_hits) > 0)
      self.assertTrue(((floor_hits[:, 0] >= near) & (floor_hits[:, 0] <= far)).all())
      self.assertTrue(torch.isclose(hits[:, 2], torch.tensor(0.0), atol=1e-5).any())
      for _ in range(4):
        env.step(actions)
      self.assertFalse(env.termination_manager.get_term(BOTTOM_TERM).item())

      env.reset()
      near = goal.edges_w[0, 0, 0].item()
      far = goal.far_edge[0].item()
      center = (near + far) / 2
      place(center, y, 0.32)
      # Put one actual foot sphere slightly into the bottom of the opening.
      foot = goal.foot_pos_w[0, 0].clone()
      place(center + (center - foot[0].item()), y, 0.32 - GAP_DEPTH + 0.014 - foot[2].item())
      _, _, terminated, timeout, _ = env.step(actions)
      self.assertTrue(terminated.item())
      self.assertFalse(timeout.item())
      self.assertTrue(env.termination_manager.get_term(BOTTOM_TERM).item())
      self.assertFalse(env.termination_manager.get_term(SUCCESS_TERM).item())

      thighs, _ = goal.robot.find_joints(".*thigh_joint")
      calves, _ = goal.robot.find_joints(".*calf_joint")
      # Extended thighs put the knees on the ground. Folding the thighs
      # further lowers the torso onto the platform.
      for thigh_angle, height, body_penalty in ((0.0, 0.20, 0.0), (1.30, 0.10, -3.0)):
        env.reset()
        target = goal.goal_w[0]
        default = goal.robot.data.default_joint_pos
        folded = default.clone()
        folded[:, thighs] = thigh_angle
        folded[:, calves] = -2.60
        goal.robot.write_joint_state_to_sim(folded, torch.zeros_like(folded))
        place(target[0].item(), target[1].item(), height, goal.goal_heading_w[0].item())
        folded_actions = (folded - default) / cfg.actions["joint_pos"].scale
        _, _, terminated, _, _ = env.step(folded_actions)
        self.assertFalse(terminated.item())
        self.assertTrue(nonfoot_ground_contact(env).item())
        terms = dict(env.reward_manager.get_active_iterable_terms(0))
        self.assertEqual(terms["body_ground_contact"][0], body_penalty)
        self.assertEqual(terms["stable_landing"][0], 0.0)

      env.reset()
      target = goal.goal_w[0]
      place(target[0].item(), target[1].item(), 0.32, goal.goal_heading_w[0].item())
      for step in range(100):
        _, reward, terminated, _, _ = env.step(actions)
        if terminated.item():
          self.assertGreaterEqual(step + 1, 10)
          break
      self.assertTrue(env.termination_manager.get_term(SUCCESS_TERM).item())
      self.assertFalse(env.termination_manager.get_term(BOTTOM_TERM).item())
      self.assertGreater(reward.item(), 9.0)
    finally:
      env.close()


  def test_curriculum_updates_at_reset_after_ten_timeouts(self):
    cfg = load_env_cfg(GAP_TASK_ID)
    cfg.scene.num_envs = 2
    cfg.episode_length_s = 0.02
    cfg.seed = 21
    env = make_env(cfg, device="cpu")
    try:
      terrain = env.scene.terrain
      terrain.terrain_levels[:] = torch.tensor([2, 1])
      env.reset()
      goal = gap_goal(env)
      widths = [goal.gap_width.tolist()]
      for i in range(10):
        _, _, terminated, timeout, _ = env.step(torch.zeros(2, 12))
        self.assertFalse(terminated.any().item())
        self.assertTrue(timeout.all().item())
        expected = [2, 1] if i < 9 else [1, 0]
        self.assertEqual(terrain.terrain_levels.tolist(), expected)
        widths.append(goal.gap_width.tolist())
        for level, width in zip(expected, widths[-1], strict=True):
          lo, hi = GAP_LEVEL_WIDTHS[level]
          self.assertLessEqual(lo, width)
          self.assertLessEqual(width, hi)
      self.assertGreater(len(set(row[0] for row in widths[:-1])), 1)
    finally:
      env.close()

  def test_nonfinite_rollout_writes_replay_snapshot(self):
    cfg = load_env_cfg(GAP_TASK_ID, play=True)
    cfg.seed = 21
    with TemporaryDirectory() as directory:
      cfg.sim.nan_guard.output_dir = directory
      env = make_env(cfg, device="cpu")
      try:
        env.reset()
        env.sim.data.qvel[0, 0] = torch.inf
        with self.assertRaises(FloatingPointError):
          env.recorder_manager.record_post_reset(torch.tensor([0]))
        snapshots = list(Path(directory).glob("gap_nonfinite_*"))
        self.assertEqual(len(snapshots), 1)
        self.assertTrue((snapshots[0] / "model.mjb").is_file())
        data = torch.load(snapshots[0] / "transition.pt", weights_only=True)
        self.assertEqual(data["env_ids"].tolist(), [0])
        self.assertTrue(data["qvel"][0, 0].isinf())
      finally:
        env.close()


if __name__ == "__main__":
  unittest.main()
