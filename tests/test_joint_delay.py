"""CPU checks of the actual Go2 delayed actuators and compiled MJCF."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from mjlab.actuator import BuiltinActuatorGroup, BuiltinPositionActuatorCfg
from mjlab.entity import Entity
from src.assets.robots import get_go2_robot_cfg
from src.tasks.velocity.config.go2.common import make_go2_common_env_cfg


class JointDelayTests(unittest.TestCase):
  def build_actuators(self, fixed_lag=None):
    cfg = make_go2_common_env_cfg().scene.entities["robot"]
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
    builtin, custom = BuiltinActuatorGroup.process(robot.actuators)
    self.assertEqual(len(custom), 0)
    builtin.initialize(2, "cpu")
    data = SimpleNamespace(
      joint_pos_target=torch.zeros(2, model.njnt - 1),
      ctrl=torch.zeros(2, model.nu),
    )
    def write_ctrl(values, ids):
      data.ctrl[:, ids] = values
    data.write_ctrl = write_ctrl
    return robot.actuators, builtin, data

  @staticmethod
  def command(first, second):
    # Distinct targets catch incorrect joint/ctrl index routing after fusion.
    return torch.tensor([first, second], dtype=torch.float32)[:, None] + torch.arange(12)

  def assert_controls(self, actuators, data, targets):
    for actuator in actuators:
      torch.testing.assert_close(
        data.ctrl[:, actuator.ctrl_ids], targets[:, actuator.target_ids]
      )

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
    self.assertTrue(all(type(x) is BuiltinPositionActuatorCfg
                        for x in cfg.scene.entities["robot"].articulation.actuators))
    for actuator in cfg.scene.entities["robot"].articulation.actuators:
      self.assertEqual((actuator.delay_min_lag, actuator.delay_max_lag), (0, 2))
      self.assertEqual(actuator.delay_update_period, cfg.decimation)
      self.assertFalse(actuator.delay_per_env_phase)
    self.assertTrue(all(x.delay_max_lag == 0
                        for x in get_go2_robot_cfg().articulation.actuators))

  def test_two_physics_steps_and_partial_reset(self):
    actuators, builtin, data = self.build_actuators(fixed_lag=2)
    for step in range(5):
      data.joint_pos_target = self.command(step, 100 + step)
      builtin.apply_controls(data)
      expected_step = max(0, step - 2)
      self.assert_controls(actuators, data, self.command(expected_step, 100 + expected_step))
    for actuator in actuators:
      actuator.reset(torch.tensor([0]))
    data.joint_pos_target = self.command(50, 105)
    builtin.apply_controls(data)
    # Reset env starts from its first new target; other env keeps its history.
    self.assert_controls(actuators, data, self.command(50, 103))

  def test_random_lag_is_held_for_a_control_step(self):
    torch.manual_seed(123)
    actuators, builtin, data = self.build_actuators()
    last_lags = None
    for step in range(24):
      data.joint_pos_target = self.command(step, 100 + step)
      builtin.apply_controls(data)
      lags = actuators[0]._delay_buffer.current_lags.clone()
      self.assertTrue(((lags >= 0) & (lags <= 2)).all())
      if step % 4:
        torch.testing.assert_close(lags, last_lags)
      ages = (step - lags).clamp_min(0).float()
      expected = (ages + torch.tensor([0., 100.]))[:, None] + torch.arange(12)
      self.assert_controls(actuators, data, expected)
      last_lags = lags

  def test_zero_delay_passes_targets_directly(self):
    actuators, builtin, data = self.build_actuators(fixed_lag=0)
    for step in range(3):
      data.joint_pos_target = self.command(step, 100 + step)
      builtin.apply_controls(data)
      self.assert_controls(actuators, data, data.joint_pos_target)


if __name__ == "__main__":
  unittest.main()
