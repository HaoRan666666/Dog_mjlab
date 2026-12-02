"""Regression checks for the released six-gap terrain and Teacher MDP."""

import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import mujoco
import numpy as np
import onnx
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.terrains.terrain_generator import TerrainGenerator
from mjlab.viewer.debug_visualizer import DebugVisualizer

from src.tasks.extreme_parkour.gap.config import TASK_ID, gap_teacher_env_cfg, gap_teacher_runner_cfg
from src.tasks.extreme_parkour.mdp import (
  CRITIC_HEADING_END, CRITIC_HEADING_START, CRITIC_HISTORY_START, CRITIC_PROPRIO,
  FOOT_GEOMS, HEADING_END, HEADING_START, OBS_DIM, PROPRIO, REWARD_WEIGHTS,
)
from src.tasks.extreme_parkour.gap.mdp import course_timeout, reward_terms, state, terrain_curriculum, total_reward
from src.tasks.extreme_parkour.rl import EXPLICIT_START, HISTORY_START, PRIV_START, ParkourRunner
from src.tasks.velocity.config.go2.stairs import unitree_go2_stairs_env_cfg
from src.tasks.velocity.config.go2.stairs_depth import unitree_go2_stairs_depth_env_cfg
from src.terrains.extreme_parkour_gap import (
  BORDER, HORIZONTAL_SCALE, LEVELS, NUM_GAPS, NUM_GOALS, TILE_SIZE, VERTICAL_SCALE,
  parkour_gap_terrain, parkour_gap_terrain_cfg, read_gap_grid, x_edge_mask,
)


class GapGeometryTest(unittest.TestCase):
  def test_registered_play_generates_one_course_per_level(self):
    play_cfg = load_env_cfg(TASK_ID, play=True)
    train_cfg = load_env_cfg(TASK_ID)
    play_terrain = play_cfg.scene.terrain.terrain_generator
    train_terrain = train_cfg.scene.terrain.terrain_generator
    self.assertEqual((play_terrain.num_rows, play_terrain.num_cols), (LEVELS, 1))
    self.assertEqual((train_terrain.num_rows, train_terrain.num_cols), (LEVELS, 40))

    spec = mujoco.MjSpec()
    TerrainGenerator(play_terrain).compile(spec)
    model = spec.compile()
    _, goals, gaps = read_gap_grid(model, columns=1)
    self.assertEqual(model.nhfield, LEVELS)
    self.assertEqual(goals.shape, (LEVELS, 1, NUM_GOALS, 2))
    self.assertEqual(gaps.shape, (LEVELS, 1, NUM_GAPS, 2))

  def test_single_course_matches_original_at_each_level(self):
    spec = mujoco.MjSpec()
    original = TerrainGenerator(parkour_gap_terrain_cfg(columns=1, seed=33))
    original.compile(spec)
    raw, goals, gaps = read_gap_grid(spec.compile(), columns=1)
    nx, ny = (int(length / HORIZONTAL_SCALE) for length in TILE_SIZE)
    border = int(BORDER / HORIZONTAL_SCALE)
    for level in range(LEVELS):
      with self.subTest(level=level):
        spec = mujoco.MjSpec()
        compact = TerrainGenerator(parkour_gap_terrain_cfg(seed=33, fixed_level=level))
        compact.compile(spec)
        model = spec.compile()
        self.assertEqual(model.nhfield, 1)
        fixed_raw, fixed_goals, fixed_gaps = read_gap_grid(model, columns=1, fixed_level=level)
        offset = compact.terrain_origins[0, 0, :2] - original.terrain_origins[level, 0, :2]
        np.testing.assert_array_equal(
          fixed_raw[border:border + nx, border:border + ny],
          raw[border + level * nx:border + (level + 1) * nx, border:border + ny],
        )
        np.testing.assert_allclose(fixed_goals[0, 0], goals[level, 0] + offset, atol=1e-5)
        np.testing.assert_allclose(fixed_gaps[0, 0], gaps[level, 0] + offset[0], atol=1e-5)

  @torch.no_grad()
  def test_fixed_play_speed_and_level_survive_resampling_and_reset(self):
    cfg = load_env_cfg(TASK_ID, play=True)
    cfg.commands["parkour"].speed_range = (0.6, 0.6)
    cfg.commands["parkour"].fixed_terrain_level = 9
    cfg.scene.terrain.terrain_generator = parkour_gap_terrain_cfg(fixed_level=9)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
      wrapper = RslRlVecEnvWrapper(env)
      gap = state(env)
      terrain = gap.terrain
      expected_speed = torch.tensor([0.6])
      expected_origin = terrain.terrain_origins[0, terrain.terrain_types]
      obs, _ = wrapper.reset()
      self.assertEqual(env.sim.mj_model.nhfield, 1)
      self.assertEqual(gap.terrain_levels.tolist(), [9])
      torch.testing.assert_close(gap.pos[:, :2], expected_origin[:, :2])
      torch.testing.assert_close(obs["teacher"][:, HEADING_END], expected_speed)

      action = torch.zeros_like(gap.action_term.raw_action)
      gap.command[:, 0] = 0.4
      env.episode_length_buf.fill_(round(6.0 / env.step_dt) - 1)
      obs, _, done, _ = wrapper.step(action)
      self.assertFalse(done.any())
      torch.testing.assert_close(obs["teacher"][:, HEADING_END], expected_speed)

      env.episode_length_buf.fill_(env.max_episode_length)
      obs, _, done, _ = wrapper.step(action)
      self.assertTrue(done.all())
      self.assertEqual(gap.terrain_levels.tolist(), [9])
      self.assertEqual(gap.episode_stats[9, 0].item(), 1)
      torch.testing.assert_close(gap.pos[:, :2], expected_origin[:, :2])
      torch.testing.assert_close(obs["teacher"][:, HEADING_END], expected_speed)
    finally:
      env.close()

  def test_exact_slices_spacing_and_waypoints(self):
    sizes = []
    for row in range(LEVELS):
      difficulty = row / (LEVELS - 1)
      course = parkour_gap_terrain(difficulty, np.random.default_rng(71))
      cells = round((0.1 + 0.7 * difficulty) / HORIZONTAL_SCALE)
      self.assertEqual(course.waypoints.shape, (NUM_GOALS, 2))
      self.assertEqual(course.gaps.shape, (NUM_GAPS, 2))
      self.assertTrue(np.allclose(course.gaps[:, 1] - course.gaps[:, 0], (cells // 2) * 2 * HORIZONTAL_SCALE))
      self.assertTrue(np.allclose(course.waypoints[0], (2.45, 2)))
      self.assertTrue(np.all(np.abs(course.waypoints[1:-1, 1] - 2) <= 0.40001))
      self.assertTrue(np.all(np.diff(course.waypoints[:, 0]) > 0))
      self.assertTrue(np.all(course.waypoints[1:-1, 0] < course.gaps[:, 0]))
      self.assertGreater(course.waypoints[-1, 0], course.gaps[-1, 1])
      self.assertTrue(np.all(np.diff(course.gaps, axis=0)[:, 0] >= 0.8 + cells * HORIZONTAL_SCALE - 1e-6))
      for near, far in np.rint(course.gaps / HORIZONTAL_SCALE).astype(int):
        inside = course.heights[near:far, 40]
        self.assertTrue(np.all(inside == inside[0]))
        self.assertTrue(-1 <= inside[0] * VERTICAL_SCALE <= -0.2)
        self.assertTrue(x_edge_mask(course.heights)[near:far, 40].any())
      sizes.append(2 * (cells // 2))
    self.assertEqual(sizes, [2, 4, 4, 6, 8, 10, 10, 12, 14, 16])

  def test_mujoco_collision_and_scandot_grid_share_axes(self):
    spec = mujoco.MjSpec()
    generator = TerrainGenerator(parkour_gap_terrain_cfg(columns=2, seed=33))
    generator.compile(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    raw, goals, gaps = read_gap_grid(model, columns=2)
    self.assertEqual(model.nhfield, 20)
    direction = np.array([0.0, 0.0, -1.0])
    geom_id = np.zeros(1, np.int32)
    for row, col in ((0, 0), (5, 1), (9, 0)):
      nx, ny = 360, 80
      x0, y0 = 100 + row * nx, 100 + col * ny
      unique = np.unique(raw[x0:x0 + nx, y0:y0 + ny])
      self.assertEqual(unique.size, 2)
      self.assertEqual(unique[1], 0)
      self.assertTrue(-1 <= unique[0] * VERTICAL_SCALE <= -0.2)
      for (near, far) in gaps[row, col]:
        # Locate grid vertices in a gap, away from the duplicated boundary row.
        x = np.rint(((near + far) / 2) / HORIZONTAL_SCALE) * HORIZONTAL_SCALE
        y = generator.terrain_origins[row, col, 1]
        ray = np.array([x, y, 2.0])
        distance = mujoco.mj_ray(model, data, ray, direction, None, 1, -1, geom_id)
        px, py = np.rint((ray[:2] + (95.0, 9.0)) / HORIZONTAL_SCALE).astype(int)
        self.assertLess(2 - distance, -0.10)
        self.assertAlmostEqual(2 - distance, raw[px, py] * VERTICAL_SCALE, places=4)
    self.assertEqual(goals.shape, (10, 2, 8, 2))


class GapMdpTest(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    torch.set_num_threads(2)
    cfg = gap_teacher_env_cfg(columns=1)
    cfg.scene.num_envs = 4
    cls.env = ManagerBasedRlEnv(cfg, device="cpu")
    cls.wrapper = RslRlVecEnvWrapper(cls.env)

  @classmethod
  def tearDownClass(cls):
    cls.env.close()

  @torch.inference_mode()
  def setUp(self):
    self.wrapper.reset()

  def test_waypoint_marker_centers_match_viewer_api(self):
    gap = state(self.env)
    visualizer = Mock(spec=DebugVisualizer)
    visualizer.get_env_indices.return_value = (0,)
    gap._debug_vis_impl(visualizer)

    centers = [call.args[0] for call in visualizer.add_sphere.call_args_list]
    self.assertEqual(len(centers), NUM_GOALS)
    for center in centers:
      self.assertIsInstance(center, np.ndarray)
      self.assertEqual(center.shape, (3,))
    centers = np.stack(centers)
    level = gap.terrain.terrain_levels[0]
    np.testing.assert_allclose(centers[:, :2], gap.goals[level, 0].numpy())
    np.testing.assert_allclose(centers[:, 2], 0.08)

  @torch.inference_mode()
  def test_control_matches_stairs(self):
    gap = state(self.env)
    action = gap.action_term
    for stairs in (unitree_go2_stairs_env_cfg(), unitree_go2_stairs_depth_env_cfg()):
      robot_cfg = stairs.scene.entities["robot"]
      self.assertEqual(self.env.cfg.actions, stairs.actions)
      self.assertEqual(gap.robot.cfg.articulation, robot_cfg.articulation)
      self.assertEqual(gap.robot.cfg.init_state.joint_pos, robot_cfg.init_state.joint_pos)
      self.assertEqual(self.env.step_dt, stairs.decimation * stairs.sim.mujoco.timestep)
      self.assertEqual(self.env.cfg.events["encoder_bias"], stairs.events["encoder_bias"])

    raw = torch.full_like(action.raw_action, 5.0)
    action.process_actions(raw)
    action.apply_actions()
    joints = action.target_ids
    data = gap.robot.data
    expected = data.default_joint_pos[:, joints] + raw * 0.25 - data.encoder_bias[:, joints]
    torch.testing.assert_close(data.joint_pos_target[:, joints], expected)

  @torch.inference_mode()
  def test_dynamics_matches_stairs(self):
    gap = state(self.env)
    for stairs in (unitree_go2_stairs_env_cfg(), unitree_go2_stairs_depth_env_cfg()):
      for name in ("foot_friction", "base_com", "encoder_bias", "push_robot"):
        self.assertEqual(self.env.cfg.events[name], stairs.events[name])
    self.assertNotIn("push_robot", gap_teacher_env_cfg(play=True, columns=1).events)

    model = self.env.sim.model
    nominal = self.env.sim.mj_model
    base = gap.robot.data.indexing.root_body_id
    feet = gap.robot.data.indexing.geom_ids[gap.robot.find_geoms(FOOT_GEOMS)[0]]
    friction = model.geom_friction[:, feet, 0]
    torch.testing.assert_close(friction, gap.privileged[:, 3:4].expand_as(friction))
    torch.testing.assert_close(
      model.body_ipos[:, base] - torch.as_tensor(nominal.body_ipos[base], dtype=gap.privileged.dtype),
      gap.privileged[:, :3],
    )
    mass = model.body_mass[:, base]
    torch.testing.assert_close(mass, torch.full_like(mass, float(nominal.body_mass[base])))

  @torch.inference_mode()
  def test_teacher_observation_layout(self):
    gap = state(self.env)
    action = torch.zeros_like(gap.action_term.raw_action)
    previous, _, _, _ = self.wrapper.step(action)
    obs, _, _, _ = self.wrapper.step(action)
    teacher = obs["teacher"]
    critic = obs["critic"]
    self.assertEqual(teacher.shape, (4, 614))
    self.assertEqual(critic.shape, (4, 647))
    self.assertEqual(gap.privileged.shape, (4, 4))
    proprio = teacher[:, :PROPRIO]
    torch.testing.assert_close(proprio[:, :3], critic[:, :3])
    torch.testing.assert_close(proprio[:, 3:6], gap.robot.data.projected_gravity_b)
    torch.testing.assert_close(critic[:, 3:5], gap.rpy[:, :2])
    torch.testing.assert_close(proprio[:, 6:], critic[:, 5:44])
    torch.testing.assert_close(proprio[:, HEADING_START:HEADING_END], gap.delta_yaw)
    torch.testing.assert_close(proprio[:, 8], gap.command[:, 0])
    joints = gap.action_term.target_ids
    joint_offsets = gap.robot.data.joint_pos[:, joints] - gap.robot.data.default_joint_pos[:, joints]
    torch.testing.assert_close(proprio[:, 9:21], joint_offsets)
    torch.testing.assert_close(teacher[:, EXPLICIT_START:PRIV_START], 2 * gap.lin_vel_b)
    torch.testing.assert_close(teacher[:, PRIV_START:HISTORY_START], gap.privileged)
    torch.testing.assert_close(teacher[:, PROPRIO:HISTORY_START], critic[:, CRITIC_PROPRIO:CRITIC_HISTORY_START])
    torch.testing.assert_close(critic[:, 44:48], gap.contacts.float() - 0.5)
    critic_history = critic[:, CRITIC_HISTORY_START:].reshape(4, 10, 46)
    actor_history = teacher[:, HISTORY_START:].reshape(4, 10, 43)
    torch.testing.assert_close(actor_history[..., :3], critic_history[..., :3])
    torch.testing.assert_close(actor_history[..., 6:], critic_history[..., 5:42])
    torch.testing.assert_close(actor_history[:, -1, 3:6], previous["teacher"][:, 3:6])
    torch.testing.assert_close(critic_history[:, -1, -4:], previous["critic"][:, 44:48])
    expected_history = torch.cat((
      critic[:, :CRITIC_HEADING_START], critic[:, CRITIC_HEADING_END:CRITIC_PROPRIO], proprio[:, 3:6],
    ), dim=1)
    torch.testing.assert_close(gap.history[:, -1], expected_history)

  @torch.inference_mode()
  def test_rewards_and_contacts(self):
    gap = state(self.env)
    raw = torch.zeros_like(gap.action_term.raw_action)
    obs, _, _, _ = self.wrapper.step(raw)
    self.assertEqual(obs["teacher"].shape, (4, OBS_DIM))
    self.assertTrue(torch.isfinite(obs["teacher"]).all())
    for _ in range(24):
      self.wrapper.step(raw)
    self.assertTrue((gap.foot_forces.norm(dim=-1) > 2).any())
    gap.target[:] = torch.tensor((1.0, 0.0))
    gap.velocity_w[:, 0] = torch.tensor((0.25, 1.0, -0.25, 0.0))
    gap.command[:, 0] = 0.5
    gap.target_yaw[:, 0] = gap.rpy[:, 2]
    terms = reward_terms(gap)
    self.assertEqual(terms.keys(), REWARD_WEIGHTS.keys())
    torch.testing.assert_close(terms["tracking_goal_vel"], torch.tensor((0.5, 1.0, -0.5, 0.0)), rtol=4e-5, atol=1e-7)
    torch.testing.assert_close(terms["tracking_yaw"], torch.ones(4))
    self.assertTrue(gap.torques.abs().any())
    torch.testing.assert_close(terms["torques"], gap.torques.square().sum(dim=1))
    expected = sum(terms[name] * weight * 0.02 for name, weight in REWARD_WEIGHTS.items()).clamp_min(0)
    torch.testing.assert_close(total_reward(self.env), expected)

  @torch.inference_mode()
  def test_course_cutoff_and_terminal_promotion(self):
    gap = state(self.env)
    terrain = gap.terrain
    terrain.terrain_levels[:] = torch.tensor((4, 4, 4, 9))
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    gap.command[:, 0] = 0.5
    gap.goal_index[:] = torch.tensor((0, 0, 8, 0))
    self.env.episode_length_buf[:] = torch.tensor((1000, 1001, 0, 0))
    torch.testing.assert_close(course_timeout(self.env), torch.tensor((False, True, True, False)))
    gap.attempted_step[:] = True
    self.env.termination_manager._terminated_buf[:] = True
    xaddr = gap.qadr[0]
    gap.robot.data.data.qpos[:, xaddr] = terrain.env_origins[:, 0] + torch.tensor((9., 3., 6., 9.))
    summary = terrain_curriculum(self.env, gap.env_index)
    self.assertEqual(terrain.terrain_levels[:3].tolist(), [5, 3, 4])
    self.assertIn(terrain.terrain_levels[3].item(), range(10))
    self.assertEqual(summary["promoted"], 2)

  def test_ppo_roa_and_export_are_finite(self):
    runner = ParkourRunner(self.wrapper, asdict(gap_teacher_runner_cfg()), device="cpu")
    self.assertEqual(runner.alg.critic.obs_dim, 647)
    runner.learn(1, init_at_random_ep_len=True)
    self.assertEqual(runner.alg.counter, 2)
    self.assertTrue(all(torch.isfinite(p).all() for p in runner.alg.actor.parameters()))
    policy = runner.get_inference_policy()
    obs = self.wrapper.get_observations()
    with torch.inference_mode():
      eager = policy(obs)
      scripted = torch.jit.script(policy.as_jit())(obs["teacher"])
    torch.testing.assert_close(eager, scripted)
    with TemporaryDirectory() as directory:
      runner.export_policy_to_onnx(directory)
      model = onnx.load(Path(directory) / "policy.onnx")
      onnx.checker.check_model(model)
      self.assertEqual(model.graph.input[0].type.tensor_type.shape.dim[-1].dim_value, 614)
    metadata = runner.get_policy_export_metadata("smoke")
    self.assertEqual(metadata["observation_names"], ["teacher"])
    self.assertEqual(metadata["joint_stiffness"], [20.0, 20.0, 40.0] * 4)
    self.assertEqual(metadata["joint_damping"], [1.0, 1.0, 2.0] * 4)

  @torch.inference_mode()
  def test_partial_reset_preserves_other_histories(self):
    gap = state(self.env)
    self.wrapper.step(torch.zeros_like(gap.action_term.raw_action))
    history = gap.history[1:].clone()
    observations = gap.observation[1:].clone()
    actor_observations = gap.actor_observation[1:].clone()
    self.env.reset(env_ids=torch.tensor([0]))
    torch.testing.assert_close(gap.history[1:], history)
    torch.testing.assert_close(gap.observation[1:], observations)
    torch.testing.assert_close(gap.actor_observation[1:], actor_observations)


if __name__ == "__main__":
  unittest.main()
