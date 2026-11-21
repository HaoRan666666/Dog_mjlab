from dataclasses import asdict, replace
import math
from types import SimpleNamespace
import unittest

import torch

from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from src.tasks.velocity.config.go2.gap_crossing_depth import GAP_TASK_ID


class GapConfigTest(unittest.TestCase):
  def test_observations_runner_and_inherited_terminations_match_stairs(self):
    for play in (False, True):
      stairs = load_env_cfg("Unitree-Go2-Stairs-Depth", play=play)
      gap = load_env_cfg(GAP_TASK_ID, play=play)
      self.assertEqual(stairs.observations, gap.observations)
      self.assertEqual(
        stairs.pb_depth,
        replace(gap.pb_depth, optical_quat_torso_xyzw=stairs.pb_depth.optical_quat_torso_xyzw),
      )
      for depth, expected_pitch in ((stairs.pb_depth, 30.0), (gap.pb_depth, 35.0)):
        x, _, z = depth.camera_config().torso_from_optical()[:, 2].tolist()
        self.assertAlmostEqual(math.degrees(math.atan2(-z, x)), expected_pitch, places=4)
      self.assertEqual(stairs.episode_length_s, gap.episode_length_s)
      self.assertEqual(stairs.actions, gap.actions)
      self.assertEqual(stairs.scene.entities, gap.scene.entities)
      self.assertEqual(list(gap.terminations), [*stairs.terminations, "gap_bottom_contact", "gap_success"])
      for name, term in stairs.terminations.items():
        self.assertEqual(term, gap.terminations[name])

    stairs_rl = asdict(load_rl_cfg("Unitree-Go2-Stairs-Depth"))
    gap_rl = asdict(load_rl_cfg(GAP_TASK_ID))
    stairs_rl.pop("experiment_name")
    gap_rl.pop("experiment_name")
    self.assertEqual(stairs_rl, gap_rl)


  def test_pose_keeps_stairs_tolerances_and_uses_measured_velocity(self):
    stairs_cfg = load_env_cfg("Unitree-Go2-Stairs-Depth").rewards["pose"]
    pose_cfg = load_env_cfg(GAP_TASK_ID).rewards["pose"]
    self.assertEqual(pose_cfg, replace(stairs_cfg, params={**stairs_cfg.params, "command_name": None}))

    joint_names = ["FR_hip_joint", "FR_thigh_joint", "FR_calf_joint"]
    data = SimpleNamespace(
      default_joint_pos=torch.zeros(2, 3),
      joint_pos=torch.full((2, 3), 0.15),
      root_link_lin_vel_w=torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
      root_link_ang_vel_b=torch.zeros(2, 3),
    )
    robot = SimpleNamespace(data=data, find_joints=lambda _: (list(range(3)), joint_names))
    env = SimpleNamespace(device="cpu", scene={"robot": robot})
    posture = pose_cfg.func(pose_cfg, env)
    reward = posture(env, **pose_cfg.params)
    self.assertLess(reward[0].item(), reward[1].item())


if __name__ == "__main__":
  unittest.main()
