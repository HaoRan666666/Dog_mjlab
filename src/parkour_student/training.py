"""Online action and yaw distillation on Student-driven rollouts."""

from dataclasses import asdict, dataclass
from time import perf_counter

import torch
from torch import nn

from .policy import StudentController, YAW_SLICE, yaw_ok


@dataclass(frozen=True)
class DistillationConfig:
  num_envs: int = 192
  steps_per_env: int = 120
  columns: int = 40
  seed: int = 1
  nconmax: int | None = None
  learning_rate: float = 1.0e-3
  actor_max_grad_norm: float = 1.0


def l2_distance(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  return (prediction - target.detach()).norm(dim=-1)


def yaw_distances(step, raw_observation: torch.Tensor) -> torch.Tensor:
  return l2_distance(step.yaw[step.fresh_ids], raw_observation[step.fresh_ids, YAW_SLICE])


class Distiller:
  def __init__(self, env, teacher, student, cfg: DistillationConfig):
    self.env = env
    self.teacher = teacher
    self.student = student.train()
    self.cfg = cfg
    self.device = torch.device(env.device)
    self.controller = StudentController(student, training_yaw=True)
    self.optimizer = torch.optim.Adam(
      (param for param in student.parameters() if param.requires_grad), lr=cfg.learning_rate,
    )
    with torch.no_grad():
      self.obs, _ = env.reset()

  def update(self) -> dict:
    start = perf_counter()
    if self.device.type == "cuda":
      torch.cuda.reset_peak_memory_stats(self.device)
    action_distances, heading_distances, gate_counts = [], [], []
    for _ in range(self.cfg.steps_per_env):
      raw = self.obs["teacher"]
      with torch.no_grad():
        labels = self.teacher(self.obs)
      step = self.controller.step(self.obs)
      action_distances.append(l2_distance(step.actions, labels))
      gate_counts.append(yaw_ok(raw).sum())
      if step.fresh_ids.numel():
        heading_distances.append(yaw_distances(step, raw))
      torch._assert_async(torch.isfinite(step.actions).all(), "Non-finite Student action.")
      with torch.no_grad():
        self.obs, *_ = self.env.step(step.actions.detach())

    action_loss = torch.cat(action_distances).mean()
    yaw_loss = torch.cat(heading_distances).mean() if heading_distances else action_loss.new_zeros(())
    loss = action_loss + yaw_loss
    torch._assert_async(torch.isfinite(loss), "Non-finite distillation loss.")
    self.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(
      self.student.actor.parameters(), self.cfg.actor_max_grad_norm, error_if_nonfinite=True,
    )
    for param in self.student.depth_encoder.parameters():
      if param.grad is not None:
        torch._assert_async(torch.isfinite(param.grad).all(), "Non-finite visual gradient.")
    self.optimizer.step()
    self.controller.detach()

    rollout_size = self.cfg.num_envs * self.cfg.steps_per_env
    action, yaw, ratio = torch.stack((
      action_loss.detach(), yaw_loss.detach(), torch.stack(gate_counts).sum() / rollout_size,
    )).tolist()
    return {
      "action_loss": action, "yaw_loss": yaw, "yaw_gate_true_ratio": ratio,
      "depth_labels": sum(distances.numel() for distances in heading_distances),
      "fps": rollout_size / (perf_counter() - start),
      "peak_torch_cuda_allocated_mib": (
        torch.cuda.max_memory_allocated(self.device) / 2**20 if self.device.type == "cuda" else None
      ),
    }

  def restore(self, payload: dict, teacher_hash: str) -> int:
    if payload["teacher_sha256"] != teacher_hash:
      raise ValueError("Resume requires the original Teacher checkpoint bytes.")
    if payload["training"] != asdict(self.cfg):
      raise ValueError("Resume requires the original distillation configuration.")
    optimizer_state = payload["optimizer_state_dict"]
    current = self.optimizer.state_dict()
    if optimizer_state.get("param_groups") != current["param_groups"]:
      raise ValueError("Adam configuration or parameter groups differ.")
    parameter_ids = current["param_groups"][0]["params"]
    parameters = dict(zip(parameter_ids, self.optimizer.param_groups[0]["params"], strict=True))
    states = optimizer_state.get("state")
    if not isinstance(states, dict) or not states.keys() <= parameters.keys():
      raise ValueError("Unknown parameters in the Adam state.")
    for index, buffers in states.items():
      if not isinstance(buffers, dict) or set(buffers) != {"step", "exp_avg", "exp_avg_sq"}:
        raise ValueError("Unexpected Adam state keys in the Student checkpoint.")
      param = parameters[index]
      for name, buffer in buffers.items():
        shape = () if name == "step" else param.shape
        dtype = torch.float32 if name == "step" else param.dtype
        if not isinstance(buffer, torch.Tensor) or buffer.shape != shape or buffer.dtype != dtype:
          raise ValueError(f"Invalid Adam state tensor {name}.")
        if not torch.isfinite(buffer).all():
          raise ValueError(f"Non-finite Adam state tensor {name}.")
    self.optimizer.load_state_dict(optimizer_state)
    return payload["iteration"]
