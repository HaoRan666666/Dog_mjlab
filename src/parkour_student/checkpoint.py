"""Strict, separate formats for the Teacher input and Student checkpoints."""

import hashlib
import io
import re
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from tensordict import TensorDict

from src.model_paths import require_checkpoint
from src.perception.instinct_direct_depth import DEPTH_NOISE_PROFILE, LEGACY_DEPTH_NOISE_PROFILE
from src.tasks.extreme_parkour.gap.config import gap_teacher_runner_cfg
from src.tasks.extreme_parkour.mdp import HISTORY, HISTORY_PROPRIO, OBS_DIM, PROPRIO
from src.tasks.extreme_parkour.rl import ParkourActor

from .environment import (
  CAMERA_INTERVAL, DEFAULT_DEPTH_CFG, IMAGE_SHAPE, ORIGINAL_DEPTH_CFG, NOISY_DEPTH_CFG, ParkourDepthConfig,
)
from .policy import DEPTH_OUTPUT, HIDDEN, TERRAIN_LATENT, YAW_SCALE, YAW_SLICE, YAW_THRESHOLD, ParkourStudent

FORMAT = "extreme_parkour_gap_student"
STONES_FORMAT = "extreme_parkour_stones_student"
VERSION = 1
CONTRACT = {
  "actor_observation": OBS_DIM, "proprio": PROPRIO, "history": (HISTORY, HISTORY_PROPRIO),
  "actor_input": 100, "actions": 12, "depth_image": IMAGE_SHAPE, "depth_dtype": "float32",
  "depth_interval": CAMERA_INTERVAL, "depth_delay_frames": 1, "depth_output": DEPTH_OUTPUT,
  "terrain_latent": TERRAIN_LATENT, "gru_hidden": HIDDEN, "velocity_dim": 3,
  "velocity": "true_scaled", "estimator": "frozen_in_student_actor",
  "yaw_slice": (YAW_SLICE.start, YAW_SLICE.stop), "yaw_scale": YAW_SCALE,
  "training_yaw": "signed_lt_then_detached_prediction_else_truth", "yaw_threshold": YAW_THRESHOLD,
  "play_yaw": "prediction",
}


def _contract(depth_cfg: ParkourDepthConfig) -> dict:
  return {**CONTRACT, "depth_camera": asdict(depth_cfg)}


def checkpoint_depth_cfg(payload: dict) -> ParkourDepthConfig:
  contract = payload.get("contract")
  if isinstance(contract, dict):
    camera = contract.get("depth_camera")
    if isinstance(camera, dict) and camera.get("noise_profile") == LEGACY_DEPTH_NOISE_PROFILE:
      contract = {**contract, "depth_camera": {**camera, "noise_profile": DEPTH_NOISE_PROFILE}}
  for depth_cfg in (DEFAULT_DEPTH_CFG, ORIGINAL_DEPTH_CFG, NOISY_DEPTH_CFG):
    if contract == _contract(depth_cfg):
      return depth_cfg
  raise ValueError("Student checkpoint observation, camera or yaw contract differs.")


def new_actor(*, stones: bool = False) -> ParkourActor:
  if stones:
    from src.tasks.extreme_parkour.stones.config import stones_teacher_runner_cfg

    cfg = stones_teacher_runner_cfg()
  else:
    cfg = gap_teacher_runner_cfg()
  return ParkourActor(
    TensorDict({"teacher": torch.zeros(1, OBS_DIM)}, batch_size=[1]), cfg.obs_groups, "actor", 12,
    hidden_dims=cfg.actor.hidden_dims, activation=cfg.actor.activation,
    obs_normalization=cfg.actor.obs_normalization, distribution_cfg=cfg.actor.distribution_cfg,
  )


def _load_checked(module, weights, label: str) -> None:
  if not isinstance(weights, dict):
    raise ValueError(f"Missing {label} state dictionary.")
  expected = module.state_dict()
  missing, unexpected = expected.keys() - weights.keys(), weights.keys() - expected.keys()
  if missing or unexpected:
    raise ValueError(f"{label} keys mismatch. Missing {sorted(missing)}, unexpected {sorted(unexpected)}.")
  for name, template in expected.items():
    value = weights[name]
    if not isinstance(value, torch.Tensor) or value.shape != template.shape or value.dtype != template.dtype:
      raise ValueError(f"{label}.{name} must have shape {tuple(template.shape)} and dtype {template.dtype}.")
    if not torch.isfinite(value).all():
      raise ValueError(f"Non-finite {label}.{name}.")
  module.load_state_dict(weights, strict=True)


def load_teacher(path: Path, device: str, *, stones: bool = False) -> tuple[ParkourActor, str]:
  serialized = require_checkpoint(path).read_bytes()
  payload = torch.load(io.BytesIO(serialized), map_location="cpu", weights_only=True)
  if not isinstance(payload, dict) or "format" in payload or "actor_state_dict" not in payload:
    raise ValueError("Expected an Extreme Parkour Teacher checkpoint with actor_state_dict.")
  from src.tasks.extreme_parkour.stones.config import TASK_ID as STONES_TEACHER_ID

  if (payload.get("task_id") == STONES_TEACHER_ID) != stones:
    raise ValueError("Teacher checkpoint belongs to a different terrain task.")
  actor = new_actor(stones=stones)
  _load_checked(actor, payload["actor_state_dict"], "Teacher Actor")
  actor.use_history = True
  actor.use_estimator = False
  return actor.eval().requires_grad_(False).to(device), hashlib.sha256(serialized).hexdigest()


def load_student(path: Path, device: str, *, stones: bool = False) -> tuple[ParkourStudent, dict]:
  payload = torch.load(require_checkpoint(path), map_location="cpu", weights_only=True)
  expected_format = STONES_FORMAT if stones else FORMAT
  if not isinstance(payload, dict) or payload.get("format") != expected_format or payload.get("version") != VERSION:
    raise ValueError("Expected a version-1 Student checkpoint for the selected terrain.")
  checkpoint_depth_cfg(payload)
  if type(payload.get("iteration")) is not int or payload["iteration"] < 1:
    raise ValueError("Invalid Student training iteration.")
  if not isinstance(payload.get("teacher_sha256"), str) or not re.fullmatch("[0-9a-f]{64}", payload["teacher_sha256"]):
    raise ValueError("Invalid Student Teacher provenance hash.")
  if not isinstance(payload.get("training"), dict) or not isinstance(payload.get("optimizer_state_dict"), dict):
    raise ValueError("Student checkpoint requires the training config and optimizer state.")
  model = ParkourStudent(new_actor(stones=stones))
  _load_checked(model.actor, payload.get("student_actor_state_dict"), "Student Actor")
  _load_checked(model.depth_encoder, payload.get("depth_encoder_state_dict"), "Depth Encoder")
  return model.to(device), payload


def save_student(
  path: Path, model: ParkourStudent, optimizer, training: dict, iteration: int, teacher_hash: str,
  *, depth_cfg: ParkourDepthConfig = DEFAULT_DEPTH_CFG, stones: bool = False,
):
  payload = {
    "format": STONES_FORMAT if stones else FORMAT, "version": VERSION, "contract": _contract(depth_cfg),
    "student_actor_state_dict": model.actor.state_dict(),
    "depth_encoder_state_dict": model.depth_encoder.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(), "training": training,
    "iteration": iteration, "teacher_sha256": teacher_hash,
  }
  with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
    temporary = Path(stream.name)
  try:
    torch.save(payload, temporary)
    temporary.replace(path)
  finally:
    temporary.unlink(missing_ok=True)
