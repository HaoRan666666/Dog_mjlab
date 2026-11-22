from dataclasses import asdict, replace
import math
import unittest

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

  def test_pose_reward_remains_scoped_to_stairs(self):
    for play in (False, True):
      stairs = load_env_cfg("Unitree-Go2-Stairs-Depth", play=play)
      gap = load_env_cfg(GAP_TASK_ID, play=play)
      self.assertEqual(stairs.rewards["pose"].weight, 0.5)
      self.assertNotIn("pose", gap.rewards)


if __name__ == "__main__":
  unittest.main()
