"""Visual Phase 2 policy and per-environment recurrent state."""

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn

from src.tasks.extreme_parkour.mdp import HEADING_END, HEADING_START, PROPRIO
from src.tasks.extreme_parkour.rl import EXPLICIT_START, PRIV_START, ParkourActor, history_latent

YAW_SLICE = slice(HEADING_START, HEADING_END)
YAW_THRESHOLD = 0.6
YAW_SCALE = 1.5
TERRAIN_LATENT = 32
DEPTH_OUTPUT = 34
HIDDEN = 512


class ParkourDepthEncoder(nn.Module):
  def __init__(self):
    super().__init__()
    self.cnn = nn.Sequential(
      nn.Conv2d(1, 32, kernel_size=5), nn.MaxPool2d(2), nn.ELU(),
      nn.Conv2d(32, 64, kernel_size=3), nn.ELU(), nn.Flatten(),
      nn.Linear(62400, 128), nn.ELU(), nn.Linear(128, TERRAIN_LATENT), nn.ELU(),
    )
    self.fusion = nn.Sequential(nn.Linear(TERRAIN_LATENT + PROPRIO, 128), nn.ELU(), nn.Linear(128, 32))
    self.gru = nn.GRU(input_size=32, hidden_size=HIDDEN, num_layers=1)
    self.output = nn.Sequential(nn.Linear(HIDDEN, DEPTH_OUTPUT), nn.Tanh())

  def forward(self, image, proprio, hidden):
    masked = proprio.clone()
    masked[:, YAW_SLICE] = 0
    fused = self.fusion(torch.cat((self.cnn(image), masked), dim=-1))
    feature, hidden = self.gru(fused.unsqueeze(0), hidden)
    return self.output(feature.squeeze(0)), hidden


def yaw_ok(observation: torch.Tensor) -> torch.Tensor:
  return observation[:, HEADING_START] < YAW_THRESHOLD


class ParkourStudent(nn.Module):
  def __init__(self, actor: ParkourActor):
    super().__init__()
    self.actor = actor
    self.actor.estimator.requires_grad_(False)
    self.depth_encoder = ParkourDepthEncoder()

  @classmethod
  def from_teacher(cls, teacher: ParkourActor) -> "ParkourStudent":
    return cls(deepcopy(teacher).requires_grad_(True)).to(next(teacher.parameters()).device)

  def actor_input(self, observation, terrain, yaw, *, training_yaw: bool, use_estimator: bool):
    proprio = observation[:, :PROPRIO].clone()
    heading = yaw.detach()
    if training_yaw:
      heading = torch.where(yaw_ok(observation).unsqueeze(1), heading, proprio[:, YAW_SLICE])
    proprio[:, YAW_SLICE] = heading
    velocity = (
      self.actor.estimator(proprio) if use_estimator else observation[:, EXPLICIT_START:PRIV_START]
    )
    dynamics = history_latent(self.actor.history_encoder, observation)
    return torch.cat((proprio, terrain, velocity, dynamics), dim=-1)


@dataclass
class StudentStep:
  actions: torch.Tensor
  yaw: torch.Tensor
  fresh_ids: torch.Tensor


class StudentController:
  def __init__(self, model: ParkourStudent, *, training_yaw: bool = False, use_estimator: bool = False):
    self.model = model
    self.training_yaw = training_yaw
    self.use_estimator = use_estimator
    self.hidden: torch.Tensor | None = None
    self.visual: torch.Tensor | None = None
    self.frame_info: torch.Tensor | None = None

  def step(self, obs) -> StudentStep:
    proprio = obs["teacher"]
    frame_info = obs["depth_frame_info"]
    if self.hidden is None:
      self.hidden = proprio.new_zeros(1, proprio.shape[0], HIDDEN)
      self.visual = proprio.new_zeros(proprio.shape[0], DEPTH_OUTPUT)
      self.frame_info = torch.full_like(frame_info, -1)

    assert self.visual is not None and self.frame_info is not None
    fresh = (frame_info != self.frame_info).any(dim=1).nonzero(as_tuple=True)[0]
    if fresh.numel():
      reset = frame_info[fresh, 1] != self.frame_info[fresh, 1]
      hidden = self.hidden[:, fresh].masked_fill(reset[None, :, None], 0)
      visual, hidden = self.model.depth_encoder(obs["depth_image"][fresh], proprio[fresh, :PROPRIO], hidden)
      self.hidden = self.hidden.index_copy(1, fresh, hidden)
      self.visual = self.visual.index_copy(0, fresh, visual)
      self.frame_info = frame_info.clone()

    terrain = self.visual[:, :TERRAIN_LATENT]
    yaw = YAW_SCALE * self.visual[:, TERRAIN_LATENT:]
    features = self.model.actor_input(
      proprio, terrain, yaw, training_yaw=self.training_yaw, use_estimator=self.use_estimator,
    )
    return StudentStep(self.model.actor.mlp(features), yaw, fresh)

  def __call__(self, obs) -> torch.Tensor:
    return self.step(obs).actions

  def detach(self) -> None:
    if self.hidden is not None and self.visual is not None:
      self.hidden = self.hidden.detach()
      self.visual = self.visual.detach()
