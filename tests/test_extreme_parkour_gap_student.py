"""Regression tests for Phase 2's policy, state handling and checkpoint contract."""

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from src.perception.instinct_direct_depth import LEGACY_DEPTH_NOISE_PROFILE
from src.playback.depth_images import depth_snapshot
from src.parkour_student.checkpoint import checkpoint_depth_cfg, load_student, load_teacher, new_actor, save_student
from src.parkour_student.environment import (
  CAMERA_INTERVAL, DEFAULT_DEPTH_CFG, IMAGE_SHAPE, NOISY_DEPTH_CFG, ORIGINAL_DEPTH_CFG,
  ParkourDepthEnv, student_env_cfg,
)
from src.parkour_student.policy import ParkourStudent, StudentController, YAW_SLICE, yaw_ok
from src.parkour_student.training import DistillationConfig, Distiller, l2_distance, yaw_distances


def observations(n=4):
  return {
    "teacher": torch.randn(n, 614),
    "depth_image": torch.rand(n, *IMAGE_SHAPE) - 0.5,
    "depth_frame_info": torch.zeros(n, 2, dtype=torch.long),
  }


class ParkourStudentTest(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(17)
    self.teacher = new_actor()
    self.teacher.use_history = True
    self.teacher.eval().requires_grad_(False)
    self.student = ParkourStudent.from_teacher(self.teacher)

  def test_shapes_and_student_input_sources(self):
    _, student = self.teacher, self.student
    obs = observations()
    shapes = {}
    for name, mod in (
      ("conv", student.depth_encoder.cnn[3]), ("cnn", student.depth_encoder.cnn),
      ("fusion", student.depth_encoder.fusion), ("gru", student.depth_encoder.gru),
      ("head", student.depth_encoder.output), ("history", student.actor.history_encoder),
      ("actor", student.actor.mlp),
    ):
      def record(_, args, result, name=name):
        output = result[0] if name == "gru" else result
        shapes[name] = (tuple(args[0].shape), tuple(output.shape))
      mod.register_forward_hook(record)

    controller = StudentController(student)
    step = controller.step(obs)
    assert obs["depth_image"].shape == (4, 1, 58, 87)
    assert shapes == {
      "conv": ((4, 32, 27, 41), (4, 64, 25, 39)), "cnn": ((4, 1, 58, 87), (4, 32)),
      "fusion": ((4, 77), (4, 32)), "gru": ((1, 4, 32), (1, 4, 512)),
      "head": ((4, 512), (4, 34)), "history": ((4, 10, 43), (4, 20)), "actor": ((4, 100), (4, 12)),
    }
    assert controller.hidden.shape == (1, 4, 512)
    assert controller.visual.shape == (4, 34)
    assert step.actions.shape == (4, 12) and step.yaw.shape == (4, 2)
    raw = obs["teacher"]
    terrain = controller.visual[:, :32]
    inputs = student.actor_input(raw, terrain, step.yaw, training_yaw=False, use_estimator=False)
    assert inputs[:, :45].shape == (4, 45) and inputs[:, 45:77].shape == (4, 32)
    torch.testing.assert_close(inputs[:, 45:77], terrain)
    torch.testing.assert_close(inputs[:, 77:80], raw[:, 177:180])
    changed = {**obs, "teacher": raw.clone()}
    changed["teacher"][:, 45:177] += 113
    changed["teacher"][:, 180:184] += 47
    torch.testing.assert_close(StudentController(student)(changed), step.actions)
    with_estimator = student.actor_input(raw, terrain, step.yaw, training_yaw=False, use_estimator=True)
    torch.testing.assert_close(with_estimator[:, 77:80], student.actor.estimator(inputs[:, :45]))
    torch.testing.assert_close(with_estimator[:, 80:], inputs[:, 80:])


  def test_copy_and_gradient_routes(self):
    teacher, student = self.teacher, self.student
    initial = deepcopy(teacher.state_dict())
    for teacher_param, student_param in zip(teacher.parameters(), student.actor.parameters(), strict=True):
      torch.testing.assert_close(student_param, teacher_param, rtol=0, atol=0)
      assert teacher_param.data_ptr() != student_param.data_ptr()
      assert not teacher_param.requires_grad

    obs = observations()
    labels = teacher(obs)
    step = StudentController(student, training_yaw=True).step(obs)
    action = l2_distance(step.actions, labels).mean()
    yaw = yaw_distances(step, obs["teacher"]).mean()
    assert torch.isfinite(action) and torch.isfinite(yaw)
    action.backward(retain_graph=True)
    assert student.depth_encoder.output[0].weight.grad[-2:].count_nonzero() == 0
    for param in (
      student.actor.mlp[0].weight, student.actor.history_encoder[0].weight,
      student.depth_encoder.cnn[0].weight, student.depth_encoder.gru.weight_ih_l0,
    ):
      assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.count_nonzero() > 0
    yaw.backward()
    assert student.depth_encoder.output[0].weight.grad[-2:].count_nonzero() > 0
    assert all(param.grad is None or torch.isfinite(param.grad).all() for param in student.parameters())
    for module in (student.actor.estimator, student.actor.scan_encoder, student.actor.priv_encoder, teacher):
      assert all(param.grad is None for param in module.parameters())
    torch.optim.Adam(student.parameters(), lr=1e-3).step()
    assert not torch.equal(student.actor.mlp[0].weight, initial["mlp.0.weight"])
    for name, val in teacher.state_dict().items():
      torch.testing.assert_close(initial[name], val, rtol=0, atol=0)


  def test_signed_yaw_gate_and_targets(self):
    _, student = self.teacher, self.student
    obs = observations()
    raw = obs["teacher"]
    raw[:, 6] = torch.tensor([0.59, 0.6, 0.61, -0.8])
    raw[:, 7] = torch.tensor([0.1, 0.2, 0.3, 0.4])
    snapshot = raw.clone()
    fusion = []
    student.depth_encoder.fusion.register_forward_pre_hook(lambda _, args: fusion.append(args[0].detach()))
    controller = StudentController(student, training_yaw=True)
    step = controller.step(obs)
    assert yaw_ok(raw).tolist() == [True, False, False, True]
    assert not fusion[0][:, 32 + 6:32 + 8].count_nonzero()
    torch.testing.assert_close(fusion[0][:, 32:32 + 6], raw[:, :6])
    terrain = controller.visual[:, :32]
    train = student.actor_input(raw, terrain, step.yaw, training_yaw=True, use_estimator=False)
    play = student.actor_input(raw, terrain, step.yaw, training_yaw=False, use_estimator=False)
    torch.testing.assert_close(play[:, YAW_SLICE], step.yaw)
    torch.testing.assert_close(train[[0, 3], YAW_SLICE], step.yaw[[0, 3]])
    torch.testing.assert_close(train[[1, 2], YAW_SLICE], raw[[1, 2], YAW_SLICE])
    torch.testing.assert_close(yaw_distances(step, raw), (step.yaw - snapshot[:, YAW_SLICE]).norm(dim=-1))
    torch.testing.assert_close(raw, snapshot)


  def test_recurrence_partial_reset_and_detach(self):
    _, student = self.teacher, self.student
    obs = observations(2)
    controller = StudentController(student)
    assert controller.step(obs).fresh_ids.tolist() == [0, 1]
    first_hidden = controller.hidden.clone()
    first_visual = controller.visual.clone()
    obs["depth_image"] = obs["depth_image"].flip(3)
    assert controller.step(obs).fresh_ids.numel() == 0
    torch.testing.assert_close(controller.hidden, first_hidden, rtol=0, atol=0)
    torch.testing.assert_close(controller.visual, first_visual, rtol=0, atol=0)

    obs["depth_frame_info"][:, 0] += 1
    assert controller.step(obs).fresh_ids.tolist() == [0, 1]
    assert not torch.equal(controller.hidden, first_hidden)
    other_hidden = controller.hidden[:, 1].clone()
    other_visual = controller.visual[1].clone()
    obs["depth_frame_info"][0] += 1
    assert controller.step(obs).fresh_ids.tolist() == [0]
    fresh = StudentController(student)
    fresh.step({name: tensor[:1] for name, tensor in obs.items()})
    torch.testing.assert_close(controller.hidden[:, :1], fresh.hidden)
    torch.testing.assert_close(controller.visual[:1], fresh.visual)
    torch.testing.assert_close(controller.hidden[:, 1], other_hidden, rtol=0, atol=0)
    torch.testing.assert_close(controller.visual[1], other_visual, rtol=0, atol=0)
    assert controller.hidden.grad_fn and controller.visual.grad_fn
    controller.detach()
    assert controller.hidden.grad_fn is None and controller.visual.grad_fn is None
    next_step = controller.step(obs)
    assert next_step.fresh_ids.numel() == 0
    next_step.actions.norm().backward()


  def test_checkpoint_format_and_validation(self):
    teacher, student = self.teacher, self.student
    temp = TemporaryDirectory()
    self.addCleanup(temp.cleanup)
    tmp_path = Path(temp.name)
    teacher_file = tmp_path / "teacher.pt"
    student_file = tmp_path / "student.pt"
    torch.save({"actor_state_dict": teacher.state_dict()}, teacher_file)
    restored, digest = load_teacher(teacher_file, "cpu")
    assert restored.use_history and not restored.use_estimator
    opt = torch.optim.Adam(student.parameters())
    save_student(student_file, student, opt, asdict(DistillationConfig()), 2, digest)
    recovered, payload = load_student(student_file, "cpu")
    assert payload["iteration"] == 2 and payload["teacher_sha256"] == digest
    assert checkpoint_depth_cfg(payload) == DEFAULT_DEPTH_CFG
    obs = observations(1)
    torch.testing.assert_close(StudentController(student)(obs), StudentController(recovered)(obs))
    with self.assertRaisesRegex(ValueError, "Teacher checkpoint"):
      load_teacher(student_file, "cpu")
    with self.assertRaisesRegex(ValueError, "Student checkpoint"):
      load_student(teacher_file, "cpu")
    broken = dict(teacher.state_dict())
    broken["mlp.0.weight"] = broken["mlp.0.weight"][:, :-1]
    torch.save({"actor_state_dict": broken}, teacher_file)
    with self.assertRaisesRegex(ValueError, "Teacher Actor.mlp.0.weight"):
      load_teacher(teacher_file, "cpu")
    payload["contract"]["yaw_threshold"] = 0.8
    torch.save(payload, student_file)
    with self.assertRaisesRegex(ValueError, "contract"):
      load_student(student_file, "cpu")
    save_student(student_file, student, opt, asdict(DistillationConfig()), 2, digest, depth_cfg=ORIGINAL_DEPTH_CFG)
    _, original_payload = load_student(student_file, "cpu")
    assert checkpoint_depth_cfg(original_payload) == ORIGINAL_DEPTH_CFG

    save_student(student_file, student, opt, asdict(DistillationConfig()), 2, digest, depth_cfg=NOISY_DEPTH_CFG)
    _, noisy_payload = load_student(student_file, "cpu")
    assert noisy_payload["contract"]["depth_camera"]["noise_profile"] == "depth_noise"
    assert checkpoint_depth_cfg(noisy_payload) == NOISY_DEPTH_CFG
    noisy_payload["contract"]["depth_camera"]["noise_profile"] = LEGACY_DEPTH_NOISE_PROFILE
    torch.save(noisy_payload, student_file)
    _, legacy_payload = load_student(student_file, "cpu")
    assert checkpoint_depth_cfg(legacy_payload) == NOISY_DEPTH_CFG


  def test_distillation_steps_with_student_actions(self):
    teacher, student = self.teacher, self.student
    first_obs = observations(2)
    student_actions = StudentController(student, training_yaw=True)(first_obs).detach()
    assert not torch.allclose(student_actions, teacher(first_obs))

    class RecordingEnv:
      device = "cpu"

      def reset(self):
        return first_obs, {}

      def step(self, action):
        assert not action.requires_grad
        if not hasattr(self, "record"):
          self.record = action.clone()
        return first_obs, None, None, None, {}

    env = RecordingEnv()
    cfg = DistillationConfig(num_envs=2, steps_per_env=2)
    runner = Distiller(env, teacher, student, cfg)
    result = runner.update()
    torch.testing.assert_close(env.record, student_actions)
    assert result["depth_labels"] == 2
    assert result["action_loss"] > 0 and result["yaw_loss"] > 0
    assert runner.update()["depth_labels"] == 0
    payload = {
      "teacher_sha256": "teacher-hash", "training": asdict(cfg), "iteration": 2,
      "optimizer_state_dict": deepcopy(runner.optimizer.state_dict()),
    }
    assert runner.restore(payload, "teacher-hash") == 2
    with self.assertRaisesRegex(ValueError, "original Teacher"):
      runner.restore(payload, "different-teacher-hash")
    first_state = next(iter(payload["optimizer_state_dict"]["state"].values()))
    first_state["exp_avg"] = first_state["exp_avg"].flatten()[:1]
    with self.assertRaisesRegex(ValueError, "Adam state tensor exp_avg"):
      runner.restore(payload, "teacher-hash")


  def test_real_camera_frame_timing_delay_and_reset(self):
    env = ParkourDepthEnv(student_env_cfg(num_envs=2, seed=17, columns=1, nconmax=48), "cpu")
    try:
      obs, _ = env.reset()
      image, counters = obs["depth_image"], obs["depth_frame_info"]
      assert image.shape == (2, 1, 58, 87) and image.dtype == torch.float32
      assert torch.isfinite(image).all() and image.std() > 0
      rays = env.depth_sensor._cached_world_rays.reshape(2, 60, 106, 3)
      optical_axis = rays[:, 29:31, 52:54].mean(dim=(1, 2))
      pitch = torch.rad2deg(torch.atan2(-optical_axis[:, 2], optical_axis[:, :2].norm(dim=1)))
      torch.testing.assert_close(pitch, torch.full_like(pitch, 30.0), atol=1e-4, rtol=0)
      for _ in range(CAMERA_INTERVAL - 1):
        obs, *_ = env.step(torch.zeros(2, 12))
        torch.testing.assert_close(obs["depth_frame_info"], counters)
        torch.testing.assert_close(obs["depth_image"], image)
      obs, *_ = env.step(torch.zeros(2, 12))
      torch.testing.assert_close(obs["depth_frame_info"][:, 0], counters[:, 0] + 1)
      torch.testing.assert_close(obs["depth_image"], image)
      actor_depth = obs["depth_image"][0, 0].clone()
      raw, processed, displayed, delay = depth_snapshot(env, 0, 0, normalized_range=(-0.5, 0.5))
      assert raw.shape == (60, 106) and processed.shape == (58, 87) and delay == 1
      expected_pixels = ((actor_depth + 0.5).clamp(0, 1) * 255).round().byte()
      torch.testing.assert_close(torch.from_numpy(displayed), expected_pixels)
      torch.testing.assert_close(obs["depth_image"][0, 0], actor_depth)
      snapshot = obs["depth_frame_info"].clone()
      obs, _ = env.reset(env_ids=torch.tensor([0]))
      assert (obs["depth_frame_info"] - snapshot).tolist() == [[1, 1], [0, 0]]
      torch.testing.assert_close(obs["depth_image"][1], image[1])
      torch.testing.assert_close(obs["depth_image"][0, 0], env.depth_runtime.processed_frame[0])
    finally:
      env.close()
