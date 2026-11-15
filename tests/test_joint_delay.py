"""CPU checks of the actual Go2 delayed actuators and compiled MJCF."""

import unittest
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import torch

from mjlab.actuator import ActuatorCmd, BuiltinActuatorGroup, DelayedActuatorCfg
from mjlab.entity import Entity
from src.assets.robots import get_go2_robot_cfg
from src.tasks.velocity.config.go2.common import make_go2_common_env_cfg


class JointDelayTests(unittest.TestCase):
  def build_actuators(self, fixed_lag=None):
    cfg = deepcopy(make_go2_common_env_cfg().scene.entities["robot"])
    if fixed_lag is not None:
      for actuator in cfg.articulation.actuators:
        actuator.delay_min_lag = fixed_lag
        actuator.delay_max_lag = fixed_lag
    robot = Entity(cfg)
    model = robot.compile()
    # Actuator initialization only needs the compiled control indexing and
    # batch size; no Warp simulator or GPU is needed for command-buffer tests.
    robot.indexing = robot._compute_indexing(model, "cpu")
    for actuator in robot.actuators:
      actuator.initialize(model, None, SimpleNamespace(nworld=2), "cpu")
    return robot.actuators

  @staticmethod
  def command(first, second):
    targets = torch.tensor([[first] * 4, [second] * 4], dtype=torch.float32)
    zeros = torch.zeros_like(targets)
    return ActuatorCmd(targets, zeros, zeros, zeros, zeros)

  def test_compiled_robot_and_joint_order_unchanged(self):
    baseline = Entity(get_go2_robot_cfg())
    cfg = make_go2_common_env_cfg()
    delayed = Entity(cfg.scene.entities["robot"])
    self.assertEqual(baseline.joint_names, delayed.joint_names)
    a, b = baseline.compile(), delayed.compile()
    self.assertEqual(a.nu, 12)
    self.assertEqual(b.nu, 12)
    for field in (
      "body_mass", "body_inertia", "body_pos", "body_quat", "dof_armature",
      "dof_damping", "jnt_range", "actuator_trnid", "actuator_gainprm",
      "actuator_biasprm", "actuator_forcerange", "geom_contype",
      "geom_conaffinity", "geom_friction", "geom_group",
    ):
      np.testing.assert_array_equal(getattr(a, field), getattr(b, field), err_msg=field)
    self.assertTrue(all(isinstance(x, DelayedActuatorCfg)
                        for x in cfg.scene.entities["robot"].articulation.actuators))
    self.assertFalse(any(isinstance(x, DelayedActuatorCfg)
                         for x in get_go2_robot_cfg().articulation.actuators))

  def test_two_physics_steps_and_partial_reset(self):
    actuators = self.build_actuators(fixed_lag=2)
    _, custom = BuiltinActuatorGroup.process(actuators)
    self.assertEqual(len(custom), 3)  # Delay must not use the direct-write fast path.
    for actuator in actuators:
      for step in range(5):
        actual = actuator.compute(self.command(step, 100 + step))
        expected_step = max(0, step - 2)
        torch.testing.assert_close(
          actual, self.command(expected_step, 100 + expected_step).position_target
        )
      actuator.reset(torch.tensor([0]))
      actual = actuator.compute(self.command(50, 105))
      # Reset env starts from its first new target; other env keeps its history.
      torch.testing.assert_close(actual, self.command(50, 103).position_target)

  def test_random_lag_is_held_for_a_control_step(self):
    torch.manual_seed(123)
    for actuator in self.build_actuators():
      last_lags = None
      for step in range(24):
        actual = actuator.compute(self.command(step, 100 + step))
        lags = actuator._delay_buffers["position"].current_lags.clone()
        self.assertTrue(((lags >= 0) & (lags <= 2)).all())
        if step % 4:
          torch.testing.assert_close(lags, last_lags)
        ages = (step - lags).clamp_min(0).float()
        expected = (ages + torch.tensor([0., 100.]))[:, None].expand(2, 4)
        torch.testing.assert_close(actual, expected)
        last_lags = lags


if __name__ == "__main__":
  unittest.main()
