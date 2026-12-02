"""Geometry, physical footholds, observation contracts, and PPO smoke tests."""

from dataclasses import asdict, replace
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.sim import Simulation, SimulationCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.terrains.terrain_generator import TerrainGenerator
from mjlab.viewer.native.visualizer import MujocoNativeDebugVisualizer
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import src.tasks  # noqa: F401
from src.tasks.extreme_parkour.gap.config import gap_teacher_env_cfg, gap_teacher_runner_cfg
from src.tasks.extreme_parkour.mdp import HEADING_END, PROPRIO, SCAN
from src.tasks.extreme_parkour.stones.config import TASK_ID, stones_teacher_env_cfg
from src.tasks.extreme_parkour.stones.mdp import (
  curriculum, illegal_body_contact, record_floor_contact, state, top_contacts, tracking_goal_vel,
)
from src.terrains.extreme_parkour_stones import (
  NUM_STONES, STONE_JITTER_X, STONE_JITTER_Y, SUPPORT_CENTERS, course_heightfield, course_supports,
  original_target, parkour_stones_terrain_cfg,
  training_curriculum,
)


class StonesGeometryTest(TestCase):
  def test_target_geometry_and_curriculum(self):
    layout = original_target
    supports = course_supports(layout)
    stones = supports[1:-1]
    expected = np.array((
      (2.6, 0.2), (2.9, -0.2), (3.2, 0.2), (3.5, -0.2), (3.8, 0.2),
      (4.1, -0.2), (4.4, 0.2), (4.7, -0.2), (5.0, 0.2), (5.3, -0.2),
    ))
    np.testing.assert_allclose([s.center for s in stones], expected)
    self.assertEqual([s.id for s in supports], list(range(12)))
    np.testing.assert_allclose([s.size for s in stones], np.full((10, 2), 0.20))
    np.testing.assert_allclose(supports[0].bounds, (0.0, 2.4, -0.8, 0.8))
    np.testing.assert_allclose(supports[-1].bounds, (5.5, 7.9, -0.8, 0.8))
    np.testing.assert_allclose([s.top_z for s in supports], np.zeros(12))
    self.assertEqual(layout.length, 7.9)
    self.assertEqual(training_curriculum[-1], layout)
    sides = (0.32, 0.29, 0.26, 0.23, 0.20)
    for stage, side in zip(training_curriculum, sides, strict=True):
      course = course_supports(stage)
      self.assertEqual(course[0].size, (2.4, 1.6))
      self.assertEqual(course[-1].size, (2.4, 1.6))
      self.assertTrue(all(stone.size == (side, side) for stone in course[1:-1]))
      self.assertAlmostEqual(stage.support_top_z - stage.void_floor_z, 0.10)
      self.assertEqual([s.center[1] > 0 for s in course[1:-1]], [True, False] * 5)
      for a, b in combinations(course, 2):
        a0, a1, a2, a3 = a.bounds
        b0, b1, b2, b3 = b.bounds
        dax, day = (STONE_JITTER_X, STONE_JITTER_Y) if 1 <= a.id <= NUM_STONES else (0.0, 0.0)
        dbx, dby = (STONE_JITTER_X, STONE_JITTER_Y) if 1 <= b.id <= NUM_STONES else (0.0, 0.0)
        self.assertTrue(
          max(a0 - dax, b0 - dbx) > min(a1 + dax, b1 + dbx)
          or max(a2 - day, b2 - dby) > min(a3 + day, b3 + dby),
        )
    alternate = replace(layout, stone_spacing_x=0.28, row_offset_y=0.17, stone_size=(0.16, 0.19))
    np.testing.assert_allclose(course_supports(alternate)[2].center, (2.88, -0.17))
    with self.assertRaisesRegex(ValueError, "touch or overlap"):
      course_supports(replace(layout, first_stone_x=2.45))

  def test_randomized_stones_use_one_mirror_and_independent_xy_draws(self):
    left = 0
    for seed in range(256):
      layout = training_curriculum[seed % len(training_curriculum)]
      reference = np.random.default_rng(seed)
      y_sign = -1 if reference.integers(2) else 1
      nominal = np.array([s.center for s in course_supports(layout)[1:-1]])
      nominal[:, 1] *= y_sign
      shifts = reference.uniform((-0.05, -0.02), (0.05, 0.02), size=(NUM_STONES, 2))
      generated = course_supports(layout, rng=np.random.default_rng(seed))
      centers = np.array([s.center for s in generated[1:-1]])
      np.testing.assert_allclose(centers, nominal + shifts)
      self.assertTrue(np.all(np.diff(centers[:, 0]) > 0))
      np.testing.assert_array_equal(np.sign(centers[:, 1]), np.sign(nominal[:, 1]))
      self.assertTrue(all(s.size == layout.stone_size for s in generated[1:-1]))
      left += centers[0, 1] > 0
    self.assertGreater(left, 100)
    self.assertLess(left, 156)

  def test_native_heightfield_edge_ramp_and_box_step(self):
    grid = course_heightfield(original_target)
    np.testing.assert_array_equal(np.unique(grid), (-0.10, 0))
    for backend in ("heightfield", "box"):
      with self.subTest(backend=backend):
        spec = mujoco.MjSpec()
        generator = TerrainGenerator(parkour_stones_terrain_cfg(curriculum=False, backend=backend))
        with patch("src.terrains.extreme_parkour_stones.course_supports",
                   side_effect=lambda layout, **_: course_supports(layout)):
          generator.compile(spec)
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        offset = generator.terrain_origins[0, 0] - original_target.spawn

        def ray(x, y):
          point = np.array((x, y, 2.0)) + offset
          distance = mujoco.mj_ray(
            model, data, point, np.array((0.0, 0.0, -1.0)),
            None, 1, -1, np.zeros(1, dtype=np.int32),
          )
          self.assertGreaterEqual(distance, 0.0)
          return point[2] - distance

        for support in course_supports(original_target):
          self.assertAlmostEqual(ray(*support.center), support.top_z, places=6)
        self.assertAlmostEqual(ray(0.2, 0.7), 0.0, places=6)
        self.assertAlmostEqual(ray(6.1, -0.7), 0.0, places=6)
        self.assertAlmostEqual(ray(2.6, 0.0), -0.10)
        self.assertAlmostEqual(ray(2.495, 0.2), -0.025 if backend == "heightfield" else -0.10, places=5)

  def test_task_registration_and_shared_interfaces(self):
    train = load_env_cfg(TASK_ID)
    play = load_env_cfg(TASK_ID, play=True)
    self.assertEqual(train.scene.terrain.terrain_generator.num_rows, 5)
    self.assertEqual(play.scene.terrain.terrain_generator.num_rows, 1)
    self.assertFalse(play.scene.terrain.terrain_generator.curriculum)
    self.assertFalse(play.curriculum)
    self.assertEqual(train.commands["parkour"].required_stones, 10)
    self.assertEqual(play.commands["parkour"].required_stones, 10)
    gap = gap_teacher_env_cfg()
    self.assertEqual(train.actions, gap.actions)
    self.assertEqual(train.observations, gap.observations)
    self.assertEqual(train.scene.entities["robot"], gap.scene.entities["robot"])
    self.assertEqual(train.sim, gap.sim)
    self.assertEqual(load_rl_cfg(TASK_ID).actor, gap_teacher_runner_cfg().actor)
    self.assertEqual(load_rl_cfg(TASK_ID).critic, gap_teacher_runner_cfg().critic)
    self.assertFalse(load_rl_cfg(TASK_ID).resume)
    self.assertEqual(load_rl_cfg(TASK_ID).experiment_name, "go2_extreme_parkour_stones_teacher")

  def test_contact_classifier_checks_force_normal_position_and_safety_margin(self):
    n = 8
    foot = torch.tensor([1.0, 0.20, 0.022]).repeat(n, 1, 1)
    contact = torch.tensor([1.0, 0.20, 0.0]).repeat(n, 1, 1, 1)
    force = torch.tensor([3.0, 0.0, 0.0]).repeat(n, 1, 1, 1)
    normal = torch.tensor([0.0, 0.0, -1.0]).repeat(n, 1, 1, 1)
    found = torch.ones((n, 1, 1))
    found[1] = 0
    force[2, 0, 0, 0] = 1.0
    normal[3, 0, 0] = torch.tensor([1.0, 0.0, 0.0])
    contact[4, 0, 0, 2] = -0.10
    contact[5, 0, 0, 0] = 1.095
    foot[6, 0, 0] = 1.095
    foot[7, 0, 2] = 0.1
    safe_bounds = torch.tensor([0.92, 1.08, 0.12, 0.28]).repeat(n, 1, 1)
    valid = top_contacts(foot, torch.tensor([0.022]), contact, force, normal, found, safe_bounds, torch.zeros(n))
    self.assertEqual(valid.flatten().tolist(), [True] + [False] * (n - 1))


class StonesPhysicsTest(TestCase):
  @classmethod
  def setUpClass(cls):
    torch.set_num_threads(2)
    cfg = stones_teacher_env_cfg(play=True, columns=2)
    cfg.scene.num_envs = NUM_STONES
    # These edge and gap contact probes use explicit nominal coordinates.
    with patch("src.terrains.extreme_parkour_stones.course_supports",
               side_effect=lambda layout, **_: course_supports(layout)):
      cls.env = ManagerBasedRlEnv(cfg, device="cpu")

  @classmethod
  def tearDownClass(cls):
    cls.env.close()

  @torch.inference_mode()
  def setUp(self):
    self.obs, _ = self.env.reset()
    self.command = state(self.env)
    self.offset = self.command.course_offset(self.command.env_index)
    self.pose((*original_target.spawn[:2], 0.42))
    self.foot_offset = self.command.robot.data.site_pos_w[:, self.command.site_ids] - self.command.pos[:, None, :]

  def pose(self, local, quat=(1.0, 0.0, 0.0, 0.0)):
    robot, env = self.command.robot, self.env
    qpos = torch.as_tensor(local, dtype=torch.float32) + self.offset
    root = torch.cat((qpos, torch.tensor(quat).repeat(env.num_envs, 1)), dim=1)
    joints = robot.data.default_joint_pos
    robot.write_root_link_pose_to_sim(root)
    robot.write_root_link_velocity_to_sim(torch.zeros(env.num_envs, 6))
    robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
    env.sim.forward()
    env.scene.update(dt=env.physics_dt)

  def place_front_left_feet(self, xyz):
    self.pose(torch.as_tensor(xyz) - self.foot_offset[:, 0])
    self.command.advance()

  def foot_slots(self):
    sensor = self.command.top_sensor
    return tuple(
      getattr(sensor.data, field).reshape(self.env.num_envs, 4, 4, *dims)
      [:, self.command.top_channels[0], 0]
      for field, dims in (("found", ()), ("force", (3,)), ("normal", (3,)), ("pos", (3,)))
    )

  def test_loaded_spheres_settle_on_all_stone_tops_and_the_floor(self):
    spec = mujoco.MjSpec()
    generator = TerrainGenerator(parkour_stones_terrain_cfg(curriculum=False))
    generator.compile(spec)
    offset = generator.terrain_origins[0, 0] - original_target.spawn
    centers = generator.flat_patches[SUPPORT_CENTERS][0, 0, 1:-1, :2] - offset[:2]
    positions = [*centers, (2.9, 0.0)]
    radius = 0.022
    for i, (x, y) in enumerate(positions):
      body = spec.worldbody.add_body(name=f"probe_{i}", pos=np.array((x, y, 0.30)) + offset)
      body.add_freejoint()
      body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(radius, 0, 0), mass=0.25)
    sim = Simulation(num_envs=1, cfg=SimulationCfg(), spec=spec, device="cpu")
    z_indices = torch.as_tensor(sim.mj_model.jnt_qposadr + 2)
    expected = torch.tensor([radius] * NUM_STONES + [original_target.void_floor_z + radius])
    for _ in range(600):
      sim.step()
    torch.testing.assert_close(sim.data.qpos[0, z_indices], expected, atol=0.002, rtol=0)
    self.assertTrue(torch.isfinite(sim.data.qvel).all())
    self.assertLess(sim.data.qvel.abs().max().item(), 0.01)
    self.assertEqual(sim.data.nacon.item(), len(positions))

  @torch.inference_mode()
  def test_scandots_heights_layout_and_spatial_offsets(self):
    command = self.command
    n = self.env.num_envs
    self.assertEqual(self.obs["teacher"].shape, (n, 614))
    self.assertEqual(self.obs["critic"].shape, (n, 647))
    self.assertEqual(command.privileged.shape, (n, 4))
    self.assertEqual(SCAN, 132)
    self.assertEqual(command.scan.shape, (n, 132))
    self.assertEqual(self.env.action_manager.total_action_dim, 12)
    self.assertFalse(torch.allclose(self.offset[0], self.offset[-1]))
    torch.testing.assert_close(command.scan - self.offset[:, 2:3], torch.zeros_like(command.scan))
    self.pose((1.90, 0.0, 0.42))
    command.compute(0.0)
    for row in command.scan - self.offset[:, 2:3]:
      torch.testing.assert_close(row.unique(), torch.tensor([-0.10, 0.0]))
    values = command.actor_observation[:, PROPRIO:PROPRIO + SCAN]
    torch.testing.assert_close(values.unique(), torch.tensor([0.12, 0.22]))
    torch.testing.assert_close(command.scan_xy[0] - self.offset[0, :2], command.scan_xy[-1] - self.offset[-1, :2])
    torch.testing.assert_close(command.scan_support[0], command.scan_support[-1])
    expected = torch.tensor([[1.95, 0.0], [2.75, 0.0]])
    torch.testing.assert_close(command._targets(command.env_index) - self.offset[:, None, :2], expected.expand(n, 2, 2))
    torch.testing.assert_close(command.waypoints[:, -1], torch.tensor([6.70]))
    torch.testing.assert_close(command.delta_yaw, torch.zeros_like(command.delta_yaw))
    scene = mujoco.MjvScene(self.env.sim.mj_model, maxgeom=200)
    visualizer = MujocoNativeDebugVisualizer(scene, self.env.sim.mj_model, env_idx=0)
    command.debug_vis(visualizer)
    self.assertEqual(scene.ngeom, SCAN + 2)
    np.testing.assert_allclose(scene.geoms[2].pos[:2], command.scan_xy[0, 0].numpy())

  @torch.inference_mode()
  def test_all_stones_support_actual_feet_and_each_landing_only_credits_once(self):
    xyz = [(*s.center, 0.017) for s in course_supports(original_target)[1:-1]]
    self.place_front_left_feet(xyz)
    command = self.command
    self.assertEqual(command.valid_contacts[:, 0, 1:-1].nonzero().tolist(), [[i, i] for i in range(NUM_STONES)])
    self.assertTrue(command.new_landings.eq(1).all())
    found, force, normal, pos = self.foot_slots()
    self.assertTrue((found > 0).all())
    self.assertTrue((force[:, 0] > 2).all())
    self.assertTrue((normal[:, 2] < -0.99).all())
    self.assertTrue((pos[:, 2].abs() < 0.01).all())
    self.assertTrue(torch.isfinite(force).all())
    command.advance()
    self.assertFalse(command.new_landings.any())
    self.assertTrue(command.visited.sum(dim=1).eq(1).all())
    _, reward, _, _, _ = self.env.step(torch.zeros_like(command.action_term.raw_action))
    self.assertTrue(torch.isfinite(reward).all())
    self.assertTrue(torch.isfinite(self.env.sim.data.qpos).all())
    self.assertTrue(torch.isfinite(self.env.sim.data.qvel).all())

  @torch.inference_mode()
  def test_real_side_void_edge_and_air_contacts_are_excluded(self):
    self.place_front_left_feet([
      [2.6, 0.317, -0.06], [2.9, 0.0, -0.083], [2.6, 0.292, 0.017],
      [2.9, 0.0, 0.017], [2.9, -0.2, 0.16], [3.2, 0.2, 0.017],
      *([[1.0, 0.115, 0.20]] * (self.env.num_envs - 6)),
    ])
    command = self.command
    found, force, normal, pos = self.foot_slots()
    self.assertEqual((found[:6] > 0).tolist(), [True, True, True, False, False, True])
    self.assertTrue((force[[0, 1, 2, 5], 0] > 2).all())
    self.assertLess(abs(normal[0, 2].item()), 0.1)
    self.assertAlmostEqual(pos[1, 2].item(), -0.10, delta=0.005)
    self.assertLess(normal[2, 2].item(), -0.99)
    self.assertFalse(command.valid_contacts[:5, 0, 1:-1].any())
    self.assertTrue(command.valid_contacts[5, 0, 3])
    self.assertGreater((command.pos - self.offset)[1, 2].item(), 0.15)
    self.assertTrue(command.fall[1])
    self.assertTrue(torch.isfinite(force).all())
    self.assertTrue(record_floor_contact(self.env)[1])
    self.pose((*original_target.spawn[:2], 0.42))
    self.assertFalse(command.floor_contacts().any())
    command.advance()
    self.assertTrue(command.fall[1])
    command.advance()
    self.assertFalse(command.fall[1])

  @torch.inference_mode()
  def test_real_body_and_calf_contacts_do_not_credit_foot_landings(self):
    command = self.command
    self.pose((2.6, 0.2, 0.045), quat=(0.0, 1.0, 0.0, 0.0))
    command.advance()
    self.assertTrue((illegal_body_contact(self.env) > 0).all())
    self.assertFalse(command.visited.any())
    self.assertTrue(command.fall.all())
    self.pose((*original_target.spawn[:2], 0.42))
    calf_id = command.robot.find_geoms(("FL_calf1_collision",))[0][0]
    calf_offset = command.robot.data.geom_pos_w[:, calf_id] - command.pos
    self.pose(torch.tensor((2.53, 0.28, 0.025)) - calf_offset)
    command.advance()
    channel = command._channels(command.collision_sensor.primary_names, ("FL_calf1_collision",))[0]
    calf_force = command.collision_sensor.data.force[:, channel].norm(dim=-1)
    self.assertTrue((calf_force > 2.0).all())
    self.assertFalse(command.floor_contacts().any())
    self.assertFalse(command.visited.any())

  @torch.inference_mode()
  def test_waypoint_accumulates_gap_radius_time(self):
    command = self.command
    self.pose((1.95, 0.0, 0.42))
    for _ in range(3):
      command.advance()
    self.assertTrue(command.goal_index.eq(0).all())
    self.assertTrue(command.goal_timer.eq(3).all())

    self.pose((2.10, 0.15, 0.42))
    command.advance()
    self.assertTrue(command.goal_index.eq(0).all())
    self.assertTrue(command.goal_timer.eq(3).all())

    self.pose((1.95, 0.0, 0.42))
    for _ in range(3):
      command.advance()
    self.assertTrue(command.goal_index.eq(0).all())
    self.assertTrue(command.goal_timer.eq(6).all())
    command.advance()
    self.assertTrue(command.goal_index.eq(1).all())

  @torch.inference_mode()
  def test_finish_waits_for_final_waypoint_and_scores_stone_visits(self):
    command = self.command
    command.visited[0, :-1] = True
    command.visited[1] = True
    self.pose((6.7, 0.0, 0.42))
    command.advance()
    self.assertTrue(command.goal_index.eq(0).all())
    self.assertFalse(command.finish.any())

    command.goal_index.fill_(command.waypoints.shape[1] - 1)
    local = torch.tensor([5.78, 0.0, 0.017]).repeat(self.env.num_envs, 1)
    local[:, 2] -= self.foot_offset[:, 0, 2]
    self.pose(local)
    command.advance()
    self.assertTrue((command.valid_contacts[:, :, -1].sum(dim=1) >= 2).all())
    self.assertFalse(command.finish.any())

    self.pose((6.7, 0.0, 0.42))
    action = torch.zeros_like(command.action_term.raw_action)
    for _ in range(6):
      _, _, terminated, truncated, _ = self.env.step(action)
      self.assertFalse((terminated | truncated).any())
    _, _, terminated, truncated, info = self.env.step(action)
    self.assertFalse(terminated.any())
    self.assertTrue(truncated.all())
    self.assertEqual(info["log"]["Metrics/parkour/finish"], 1.0)
    self.assertAlmostEqual(info["log"]["Metrics/parkour/success"], 1 / self.env.num_envs, places=6)
    for name in self.env.cfg.rewards:
      self.assertIn(f"Episode_Reward/{name}", info["log"])
    torch.testing.assert_close(command.pos[:, 0], command.terrain.env_origins[:, 0])
    self.assertFalse(command.goal_timer.any())
    self.assertFalse(command.visited.any())
    self.assertFalse(command.new_landings.any())


class StonesPlaybackTest(TestCase):
  @torch.inference_mode()
  def test_randomized_columns_use_actual_centers_for_scans_and_contacts(self):
    cfg = stones_teacher_env_cfg(play=True, columns=2)
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg, device="cpu")
    self.addCleanup(env.close)
    env.reset()
    command = state(env)
    offset = command.course_offset(command.env_index)
    self.assertEqual(command.edge_penalty_enabled.tolist(), [True])
    centers = command.support_centers[0, command.terrain.terrain_types, 1]
    self.assertFalse(torch.allclose(centers[0], centers[1]))
    quat = torch.tensor((1.0, 0.0, 0.0, 0.0)).expand(2, 4)
    command._measure_heights(command.env_index, quat, centers + offset)
    scan_center = (command.scan_x == 0) & (command.scan_y == 0)
    self.assertEqual(command.scan_support[:, scan_center].flatten().tolist(), [1, 1])
    torch.testing.assert_close(command.scan[:, scan_center], torch.zeros(2, 1))

    robot = command.robot
    joints = robot.data.default_joint_pos
    robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
    env.sim.forward()
    toe_offset = robot.data.site_pos_w[:, command.site_ids[0]] - command.pos
    root_pos = centers + offset + torch.tensor((0.0, 0.0, 0.017)) - toe_offset
    robot.write_root_link_pose_to_sim(torch.cat((root_pos, quat), dim=1))
    env.sim.forward()
    env.scene.update(dt=env.physics_dt)
    command.advance()
    self.assertTrue(command.valid_contacts[:, 0, 1].all())

  def test_play_speed_is_fixed_on_reset_and_resampling(self):
    from scripts import play

    torch.set_num_threads(2)

    class HeadlessViewer:
      def __init__(self, env, policy):
        self.env = env
        self.policy = policy

      @torch.inference_mode()
      def run(self):
        command = state(self.env.unwrapped)
        expected = torch.tensor([0.5])
        obs, _ = self.env.reset()
        torch.testing.assert_close(obs["teacher"][:, HEADING_END], expected)

        command.command[:, 0] = 0.4
        command.time_left.zero_()
        obs, _, done, _ = self.env.step(self.policy(obs))
        torch.testing.assert_close(done, torch.zeros_like(done))
        torch.testing.assert_close(obs["teacher"][:, HEADING_END], expected)

    with patch.object(play, "ViserPlayViewer", HeadlessViewer):
      play.run_play(TASK_ID, play.PlayConfig(agent="zero", device="cpu", viewer="viser", speed=0.5))


class StonesTrainingTest(TestCase):
  def test_support_edge_contacts_at_all_levels(self):
    from src.tasks.extreme_parkour.stones.mdp import support_edge_contacts

    for layout in training_curriculum:
      supports = course_supports(layout)
      bounds = torch.tensor([[support.bounds for support in supports]])
      safe = torch.tensor([[support.safe_bounds for support in supports]])
      for support in (supports[0], supports[1], supports[-1]):
        margin = 0.02 if support.id in (0, NUM_STONES + 1) else 0.04
        self.assertAlmostEqual(support.safe_bounds[0] - support.bounds[0], margin)
        x = support.bounds[0] + margin
        y = support.center[1]
        xy = torch.tensor([[[x - 0.001, y], [x, y], [x + 0.001, y], [x - 0.001, y]]])
        contact = torch.tensor([[True, True, True, False]])
        self.assertEqual(support_edge_contacts(xy, contact, bounds, safe).item(), 1)

  def test_total_clips_only_after_combining_rewards(self):
    from types import SimpleNamespace
    from src.tasks.extreme_parkour.stones import mdp

    weights = {"motion": 1.0, "illegal_body_contact": -0.015, "fall": -0.25, "feet_edge": -1.0}
    command = SimpleNamespace(
      feet_edge_count=torch.tensor([0, 1, 2]),
      progress_delta=torch.tensor([0.04, 0.1, 0.0]), fall=torch.tensor([False, False, True]),
      metrics={f"reward/{name}": torch.zeros(3) for name in weights},
    )
    with patch.object(mdp, "state", return_value=command), patch.object(
      mdp, "motion_reward", return_value=torch.tensor([-0.03, 0.04, 0.01]),
    ), patch.object(mdp, "illegal_body_contact", return_value=torch.tensor([0, 1, 0])):
      reward = mdp.total_reward(SimpleNamespace(max_episode_length_s=16, step_dt=0.02), weights)
    torch.testing.assert_close(reward, torch.tensor([0.0, 0.005, 0.0]))

  def test_tracking_goal_vel_saturates_at_command(self):
    speeds = torch.tensor([-0.25, 0.0, 0.25, 0.5, 2.0])
    scores = tracking_goal_vel(speeds, torch.full_like(speeds, 0.5))
    torch.testing.assert_close(scores, torch.tensor([-0.25, 0.0, 0.25, 0.5, 0.5]) / 0.50001)

  def test_curriculum_and_random_initialization_ppo_checkpoint(self):
    torch.set_num_threads(2)
    cfg = load_env_cfg(TASK_ID)
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg, device="cpu")
    self.addCleanup(env.close)
    wrapper = RslRlVecEnvWrapper(env)
    command = state(env)
    self.assertTrue(command.terrain_levels.eq(0).all())
    self.assertEqual(command.edge_penalty_enabled.tolist(), [False, False, False, False, True])
    old_origins = command.terrain.env_origins.clone()
    command.terrain.terrain_levels[:] = torch.tensor([0, 2, 4, 1])
    command.success[:] = torch.tensor([True, False, True, False])
    command.visited[[0, 2]] = True
    command.attempted_step[:] = True
    env.termination_manager._terminated_buf[:] = True
    stats = curriculum(env, command.env_index)
    self.assertEqual(command.terrain_levels.tolist(), [1, 1, 4, 0])
    self.assertEqual(stats["promoted"].item(), 1)
    self.assertEqual(stats["demoted"].item(), 2)
    self.assertFalse(torch.allclose(old_origins, command.terrain.env_origins))
    env.reset()
    torch.testing.assert_close(command.pos[:, :2], command.terrain.env_origins[:, :2])
    offset = command.course_offset(command.env_index)
    probe = offset + torch.tensor((2.6, 0.02, 0.42))
    quat = torch.tensor(((1.0, 0.0, 0.0, 0.0),)).expand(4, 4)
    command._measure_heights(command.env_index, quat, probe)
    local_scan_xy = command.scan_xy - offset[:, None, :2]
    torch.testing.assert_close(local_scan_xy[0], local_scan_xy[2])
    self.assertTrue((command.scan_support[0] != command.scan_support[2]).any())
    runner_cls = load_runner_cls(TASK_ID)
    log_dir = self.enterContext(TemporaryDirectory())
    runner = runner_cls(wrapper, asdict(load_rl_cfg(TASK_ID)), log_dir=log_dir, device="cpu")
    self.assertEqual(runner.alg.actor.obs_dim, 614)
    self.assertEqual(runner.alg.critic.obs_dim, 647)
    self.assertEqual(runner.alg.actor._get_latent_dim(), 100)
    modules = {
      "actor": runner.alg.actor.mlp, "critic": runner.alg.critic,
      "estimator": runner.alg.actor.estimator, "history": runner.alg.actor.history_encoder,
    }
    initial = {key: [p.detach().clone() for p in mod.parameters()] for key, mod in modules.items()}
    gradients = {key: [] for key in modules}
    hooks = [
      param.register_hook(lambda grad, key=key: gradients[key].append(bool(torch.isfinite(grad).all())))
      for key, module in modules.items() for param in module.parameters()
    ]
    for hook in hooks:
      self.addCleanup(hook.remove)
    losses = []
    ppo_update = runner.alg.update

    def update_with_metrics():
      result = ppo_update()
      losses.append(result)
      return result

    # The first rollout transition has no log and a later transition times out.
    env.episode_length_buf[0] = env.max_episode_length - 3
    with patch.object(runner.alg, "update", side_effect=update_with_metrics) as update:
      runner.learn(1)
      update.assert_called_once()
    self.assertEqual(runner.alg.iteration, 1)
    self.assertEqual(runner.alg.counter, 2)
    self.assertTrue({"value", "surrogate", "estimator", "history", "priv_reg"} <= losses[0].keys())
    self.assertTrue(np.isfinite(list(losses[0].values())).all(), losses[0])
    for key, module in modules.items():
      params = list(module.parameters())
      self.assertTrue(any(not torch.equal(a, b) for a, b in zip(initial[key], params, strict=True)), key)
      self.assertTrue(all(torch.isfinite(p).all() for p in params), key)
      self.assertTrue(gradients[key] and all(gradients[key]), key)
    tags = EventAccumulator(log_dir).Reload().Tags()["scalars"]
    self.assertNotIn("Metrics/parkour/reward/route_progress", tags)
    expected_weights = {
      "motion": 1.0, "fall": -0.25, "feet_edge": -1.0,
      "illegal_body_contact": -0.015,
    }
    self.assertEqual(cfg.rewards["parkour"].params["weights"], expected_weights)
    for name in expected_weights:
      self.assertIn(f"Metrics/parkour/reward/{name}", tags)
    self.assertEqual(
      {tag for tag in tags if tag.startswith("Episode_Reward/")},
      {"Episode_Reward/parkour"},
    )

    with TemporaryDirectory() as directory:
      checkpoint = Path(directory) / "stones.pt"
      runner.save(str(checkpoint))
      restored = runner_cls(wrapper, asdict(load_rl_cfg(TASK_ID)), device="cpu")
      restored.load(str(checkpoint), map_location="cpu")
      self.assertEqual(restored.alg.counter, 2)
      self.assertTrue(restored.alg.estimator_optimizer.state)
      self.assertTrue(restored.alg.history_optimizer.state)
      for first, second in zip(runner.alg.actor.parameters(), restored.alg.actor.parameters(), strict=True):
        torch.testing.assert_close(first, second)
      obs = wrapper.get_observations()
      with torch.no_grad():
        actions = restored.get_inference_policy()(obs)
      self.assertEqual(actions.shape, (4, 12))
      self.assertTrue(torch.isfinite(actions).all())
      checkpoint_data = torch.load(checkpoint, weights_only=True)
      checkpoint_data.pop("task_id")
      with self.assertRaisesRegex(ValueError, "saved by the Stones Teacher"):
        restored.alg.load(checkpoint_data, load_cfg={"actor": True}, strict=True)


if __name__ == "__main__":
  main()
