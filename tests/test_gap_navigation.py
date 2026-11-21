import math
from types import SimpleNamespace as NS
import unittest

import torch

from src.tasks.velocity.mdp.gap_navigation import (
  BOTTOM_CONTACT_SENSOR, FEET_CONTACT_SENSOR, NONFOOT_CONTACT_SENSOR, SUCCESS_TERM,
  edge_clearance_cost, failure_penalty, gap_bottom_contact, gap_success,
  goal_in_base_yaw, goal_progress, nonfoot_ground_contact, stable_landing_bonus, success_bonus,
)


class GapNavigationTest(unittest.TestCase):
  def setUp(self):
    self.robot = NS(data=NS(
      root_link_pos_w=torch.tensor([[1.2, 0.0, 0.32]]),
      body_link_pos_w=torch.tensor([[[1.2, 0.0, 0.32], [0.95, 0.0, 0.20]]]),
      root_link_lin_vel_w=torch.zeros(1, 3), root_link_ang_vel_w=torch.zeros(1, 3),
      heading_w=torch.zeros(1), projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
    ))
    self.forces = torch.zeros(1, 4, 3)
    self.forces[..., 2] = -20.0
    self.bottom_history = torch.zeros(1, 4, 4, 3)
    self.nonfoot_history = torch.zeros(1, 3, 4, 3)
    self.goal = NS(
      robot=self.robot, cfg=NS(target_radius=0.22), goal_w=torch.tensor([[1.2, 0.0, 0.0]]),
      goal_heading_w=torch.zeros(1), command=torch.tensor([[0.02, 0.0, 0.0]]),
      edges_w=torch.tensor([[[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]]]),
      tile_length=6.0, tile_breadth=5.0, terrain=NS(env_origins=torch.zeros(1, 3)),
      foot_pos_w=torch.tensor([[[1.3, 0.15, 0.02], [1.3, -0.15, 0.02],
                                [0.95, 0.15, 0.02], [0.95, -0.15, 0.02]]]),
      stable_steps=torch.zeros(1, dtype=torch.long),
      landed=torch.zeros(1, dtype=torch.bool), success_rewarded=torch.zeros(1, dtype=torch.bool),
    )
    self.success = torch.tensor([False])
    self.manager = NS(
      active_terms=[SUCCESS_TERM], get_term=lambda name: self.success,
      time_outs=torch.tensor([False]), terminated=torch.tensor([False]),
    )
    self.env = NS(
      step_dt=0.02, command_manager=NS(get_term=lambda name: self.goal),
      termination_manager=self.manager,
      scene={
        FEET_CONTACT_SENSOR: NS(data=NS(found=torch.ones(1, 4), force=self.forces)),
        BOTTOM_CONTACT_SENSOR: NS(data=NS(force_history=self.bottom_history)),
        NONFOOT_CONTACT_SENSOR: NS(data=NS(force_history=self.nonfoot_history)),
      },
    )

  def test_body_frame_command_and_progress(self):
    command = goal_in_base_yaw(torch.tensor([[2.0, 0.0]]),
                               torch.tensor([math.pi / 2]), torch.tensor([-math.pi]))
    torch.testing.assert_close(command, torch.tensor([[0.0, -2.0, math.pi / 2]]))
    torch.testing.assert_close(goal_progress(self.env), torch.ones(1))
    self.robot.data.root_link_pos_w[0, 0] = 1.3
    self.assertLess(goal_progress(self.env).item(), 0)

  def test_floor_sensor_uses_history_and_force(self):
    self.assertFalse(gap_bottom_contact(self.env).item())
    self.bottom_history[0, 3, 2, 0] = 0.5
    self.assertFalse(gap_bottom_contact(self.env).item())
    self.bottom_history[0, 3, 2, 0] = 5.0
    self.assertTrue(gap_bottom_contact(self.env).item())

  def test_crossing_requires_whole_body_support_and_stability(self):
    self.goal.foot_pos_w[0, 3, 0] = 0.07  # Base is already in the target.
    self.assertFalse(gap_success(self.env, hold_time_s=self.env.step_dt).item())
    self.goal.foot_pos_w[0, 3, 0] = 0.95
    self.forces[0, 2] = 0
    self.assertFalse(gap_success(self.env, hold_time_s=self.env.step_dt).item())
    self.forces[0, 2, 2] = -20
    self.robot.data.root_link_lin_vel_w[0, 0] = 1.2
    self.assertFalse(gap_success(self.env, hold_time_s=self.env.step_dt).item())
    self.robot.data.root_link_lin_vel_w.zero_()
    self.assertFalse(gap_success(self.env, hold_time_s=2 * self.env.step_dt).item())
    self.assertTrue(gap_success(self.env, hold_time_s=2 * self.env.step_dt).item())

  def test_body_contact_interrupts_one_second_hold_and_blocks_landing_bonus(self):
    self.robot.data.root_link_pos_w[0, 0] = 0.8  # Clear of the lip but outside the target.
    self.assertFalse(gap_success(self.env).item())
    self.assertEqual(self.goal.stable_steps.item(), 0)
    self.robot.data.root_link_pos_w[0, 0] = 1.2
    for _ in range(49):
      self.assertFalse(gap_success(self.env).item())
    self.assertEqual(self.goal.stable_steps.item(), 49)

    self.nonfoot_history[0, 1, 2, 0] = 15.0
    self.assertTrue(nonfoot_ground_contact(self.env).item())
    self.assertFalse(gap_success(self.env).item())
    self.assertEqual(self.goal.stable_steps.item(), 0)
    self.assertEqual(stable_landing_bonus(self.env).item(), 0.0)

    self.nonfoot_history.zero_()
    self.robot.data.root_link_pos_w[0, 2] = 0.12
    self.assertFalse(nonfoot_ground_contact(self.env).item())
    self.assertEqual(stable_landing_bonus(self.env).item(), 1.0)
    for _ in range(49):
      self.assertFalse(gap_success(self.env).item())
    self.assertTrue(gap_success(self.env).item())

  def test_timeout_and_other_failures_take_precedence(self):
    self.manager.time_outs[:] = True
    self.assertFalse(gap_success(self.env, hold_time_s=self.env.step_dt).item())
    self.manager.time_outs[:] = False
    self.manager.terminated[:] = True
    self.assertFalse(gap_success(self.env, hold_time_s=self.env.step_dt).item())
    self.assertEqual(failure_penalty(self.env).item(), 1.0)

  def test_landing_and_success_awarded_once(self):
    self.assertEqual(stable_landing_bonus(self.env).item(), 1.0)
    self.assertEqual(stable_landing_bonus(self.env).item(), 0.0)
    self.success[:] = self.manager.terminated[:] = True
    self.assertEqual(success_bonus(self.env).item(), 1.0)
    self.assertEqual(success_bonus(self.env).item(), 0.0)
    self.assertEqual(failure_penalty(self.env).item(), 0.0)

  def test_clearance_near_edge(self):
    self.assertEqual(edge_clearance_cost(self.env).item(), 0.0)
    self.goal.foot_pos_w[0, 0, 0] = 0.25
    self.assertEqual(edge_clearance_cost(self.env).item(), 1.0)
    self.goal.foot_pos_w[0, 0, 2] = 0.2
    self.assertEqual(edge_clearance_cost(self.env).item(), 0.0)


if __name__ == "__main__":
  unittest.main()
