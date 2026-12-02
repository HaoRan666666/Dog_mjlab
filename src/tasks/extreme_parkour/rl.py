"""Extreme Parkour Phase-1 actor and PPO/ROA on the current RSL-RL API.

Adapted from d2ffe27. See docs/third_party/Extreme-Parkour-LICENSE.txt.
"""

from __future__ import annotations

from copy import deepcopy
from itertools import chain

import torch
from mjlab.rl.runner import MjlabOnPolicyRunner
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules.distribution import GaussianDistribution
from torch import nn
from torch.distributions import Normal

from .mdp import EXPLICIT, HISTORY, HISTORY_PROPRIO, OBS_DIM, PRIVILEGED, PROPRIO, SCAN, state

EXPLICIT_START = PROPRIO + SCAN
PRIV_START = EXPLICIT_START + EXPLICIT
HISTORY_START = PRIV_START + PRIVILEGED


def history_latent(encoder: nn.Module, observations: torch.Tensor) -> torch.Tensor:
  return encoder(observations[:, HISTORY_START:].reshape(-1, HISTORY, HISTORY_PROPRIO))


class ReleaseGaussian(GaussianDistribution):
  """State-independent per-joint standard deviations, as used in the release."""

  def update(self, mlp_output: torch.Tensor) -> None:
    self._distribution = Normal(mlp_output, mlp_output * 0.0 + self.std_param)


class ParkourActor(MLPModel):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    if self.obs_dim != OBS_DIM:
      raise ValueError(f"Teacher needs {OBS_DIM} observation values, got {self.obs_dim}")
    self.scan_encoder = nn.Sequential(
      nn.Linear(SCAN, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 32), nn.Tanh(),
    )
    self.priv_encoder = nn.Sequential(nn.Linear(PRIVILEGED, 64), nn.ELU(), nn.Linear(64, 20), nn.ELU())
    self.history_encoder = nn.Sequential(
      nn.Linear(HISTORY_PROPRIO, 30), nn.ELU(), ToChannelsFirst(),
      nn.Conv1d(30, 20, kernel_size=4, stride=2), nn.ELU(),
      nn.Conv1d(20, 10, kernel_size=2), nn.ELU(), nn.Flatten(), nn.Linear(30, 20), nn.ELU(),
    )
    self.estimator = nn.Sequential(nn.Linear(PROPRIO, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU(), nn.Linear(64, EXPLICIT))
    self.use_history = False
    self.use_estimator = False

  def _get_latent_dim(self) -> int:
    return PROPRIO + 32 + EXPLICIT + 20

  def get_latent(self, obs, masks=None, hidden_state=None):
    values = obs["teacher"]
    proprio = values[:, :PROPRIO]
    scan = self.scan_encoder(values[:, PROPRIO:EXPLICIT_START])
    explicit = self.estimator(proprio) if self.use_estimator else values[:, EXPLICIT_START:PRIV_START]
    if self.use_history:
      dynamics = history_latent(self.history_encoder, values)
    else:
      dynamics = self.priv_encoder(values[:, PRIV_START:HISTORY_START])
    return torch.cat((proprio, scan, explicit, dynamics), dim=1)

  def as_jit(self) -> nn.Module:
    return ParkourInference(self)

  def as_onnx(self, verbose: bool) -> nn.Module:
    return ParkourInference(self)


class ToChannelsFirst(nn.Module):
  def forward(self, value: torch.Tensor) -> torch.Tensor:
    return value.transpose(1, 2)


class ParkourInference(nn.Module):
  """Tensor-only equivalent of the official scandot play policy."""

  def __init__(self, actor: ParkourActor):
    super().__init__()
    self.scan_encoder = deepcopy(actor.scan_encoder)
    self.history_encoder = deepcopy(actor.history_encoder)
    self.mlp = deepcopy(actor.mlp)
    self.proprio = PROPRIO
    self.explicit_start = EXPLICIT_START
    self.priv_start = PRIV_START
    self.history_start = HISTORY_START
    self.history_len = HISTORY
    self.history_proprio = HISTORY_PROPRIO
    self.input_names = ["obs"]
    self.output_names = ["actions"]

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    prop = obs[:, :self.proprio]
    scan = self.scan_encoder(obs[:, self.proprio:self.explicit_start])
    explicit = obs[:, self.explicit_start:self.priv_start]
    hist = obs[:, self.history_start:].reshape(-1, self.history_len, self.history_proprio)
    return self.mlp(torch.cat((prop, scan, explicit, self.history_encoder(hist)), dim=1))

  def get_dummy_inputs(self) -> tuple[torch.Tensor]:
    return (torch.zeros(1, OBS_DIM),)


class ParkourPPO(PPO):
  """Released PPO update with explicit state estimator and online adaptation."""

  def __init__(self, actor, critic, storage, **kwargs):
    super().__init__(actor, critic, storage, **kwargs)
    self.estimator_optimizer = torch.optim.Adam(actor.estimator.parameters(), lr=1.0e-4)
    self.history_optimizer = torch.optim.Adam(actor.history_encoder.parameters(), lr=self.learning_rate)
    self.counter = 0
    self.iteration = 0

  def act(self, obs):
    torch._assert_async(torch.isfinite(obs["teacher"]).all(), "Non-finite Extreme Parkour observation")
    self.actor.use_history = self.iteration % 20 == 0
    self.actor.use_estimator = True
    actions = super().act(obs)
    self.actor.use_history = self.actor.use_estimator = False
    torch._assert_async(torch.isfinite(actions).all(), "Non-finite Extreme Parkour action")
    return actions

  def _adapt_lr(self, old_distribution: tuple[torch.Tensor, ...]) -> None:
    if self.schedule != "adaptive" or self.desired_kl is None:
      return
    with torch.no_grad():
      old_mean, old_std = old_distribution
      mean, std = self.actor.output_distribution_params
      kl = ((std / old_std + 1.0e-5).log() + (old_std.square() + (old_mean - mean).square()) / (2.0 * std.square()) - 0.5).sum(dim=-1).mean()
      if kl > 2 * self.desired_kl:
        self.learning_rate = max(1.0e-5, self.learning_rate / 1.5)
      elif 0 < kl < self.desired_kl / 2:
        self.learning_rate = min(1.0e-2, 1.5 * self.learning_rate)
    for group in self.optimizer.param_groups:
      group["lr"] = self.learning_rate

  def update(self) -> dict[str, float]:
    use_history = self.iteration % 20 == 0
    reg_coef = 0.1 * min(max((self.counter - 2000) / 3000, 0.0), 1.0)
    sums = torch.zeros(5, device=self.device)
    batches = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
    for batch in batches:
      observations = batch.observations["teacher"]
      self.actor(batch.observations, stochastic_output=True)
      log_prob = self.actor.get_output_log_prob(batch.actions)
      values = self.critic(batch.observations)
      entropy = self.actor.output_entropy.mean()
      privileged = self.actor.priv_encoder(observations[:, PRIV_START:HISTORY_START])
      with torch.no_grad():
        hist = history_latent(self.actor.history_encoder, observations)
      regularization = (privileged - hist).norm(dim=1).mean()

      estimate = self.actor.estimator(observations[:, :PROPRIO])
      estimator_loss = (estimate - observations[:, EXPLICIT_START:PRIV_START]).square().mean()
      self.estimator_optimizer.zero_grad(set_to_none=True)
      estimator_loss.backward()
      nn.utils.clip_grad_norm_(self.actor.estimator.parameters(), self.max_grad_norm, error_if_nonfinite=True)
      self.estimator_optimizer.step()

      self._adapt_lr(batch.old_distribution_params)
      ratio = (log_prob - batch.old_actions_log_prob.squeeze(-1)).exp()
      advantage = batch.advantages.squeeze(-1)
      surrogate = torch.maximum(-advantage * ratio, -advantage * ratio.clamp(1 - self.clip_param, 1 + self.clip_param)).mean()
      value_losses = (values - batch.returns).square()
      if self.use_clipped_value_loss:
        clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
        value_losses = torch.maximum(value_losses, (clipped - batch.returns).square())
      value = value_losses.mean()
      loss = surrogate + self.value_loss_coef * value - self.entropy_coef * entropy + reg_coef * regularization
      torch._assert_async(torch.isfinite(loss), "Non-finite Extreme Parkour PPO loss")
      self.optimizer.zero_grad(set_to_none=True)
      loss.backward()
      nn.utils.clip_grad_norm_(chain(self.actor.parameters(), self.critic.parameters()), self.max_grad_norm, error_if_nonfinite=True)
      self.optimizer.step()
      sums += torch.stack((value, surrogate, entropy, estimator_loss, regularization)).detach()

    self.counter += 1
    updates = self.num_learning_epochs * self.num_mini_batches
    result = dict(zip(("value", "surrogate", "entropy", "estimator", "priv_reg"), (sums / updates).tolist(), strict=True))
    result["priv_reg_coef"] = reg_coef
    if use_history:
      result["history"] = self._update_history() / updates
      self.counter += 1
    self.iteration += 1
    self.storage.clear()
    return result

  def _update_history(self) -> float:
    total_loss = torch.zeros((), device=self.device)
    for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
      observations = batch.observations["teacher"]
      with torch.no_grad():
        target = self.actor.priv_encoder(observations[:, PRIV_START:HISTORY_START])
      prediction = history_latent(self.actor.history_encoder, observations)
      loss = (target - prediction).norm(dim=1).mean()
      self.history_optimizer.zero_grad(set_to_none=True)
      loss.backward()
      nn.utils.clip_grad_norm_(self.actor.history_encoder.parameters(), self.max_grad_norm, error_if_nonfinite=True)
      self.history_optimizer.step()
      total_loss += loss.detach()
    return total_loss.item()

  def save(self) -> dict:
    return {
      **super().save(), "parkour_iteration": self.iteration, "roa_counter": self.counter,
      "estimator_optimizer_state_dict": self.estimator_optimizer.state_dict(),
      "history_optimizer_state_dict": self.history_optimizer.state_dict(),
      "learning_rate": self.learning_rate,
    }

  def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
    load_iteration = super().load(loaded_dict, load_cfg, strict)
    if load_cfg is None or load_cfg.get("optimizer"):
      self.estimator_optimizer.load_state_dict(loaded_dict["estimator_optimizer_state_dict"])
      self.history_optimizer.load_state_dict(loaded_dict["history_optimizer_state_dict"])
      self.learning_rate = loaded_dict["learning_rate"]
    if load_iteration:
      self.iteration = loaded_dict["parkour_iteration"]
      self.counter = loaded_dict["roa_counter"]
    return load_iteration


class ParkourRunner(MjlabOnPolicyRunner):
  def __init__(self, env, train_cfg, log_dir=None, device="cpu") -> None:
    # The released trainer is single-GPU. Avoid unsynchronized auxiliary updates.
    super().__init__(env, train_cfg, log_dir, device)
    if self.is_distributed:
      raise ValueError("Extreme Parkour Teacher uses a single training device")

  def load(self, path, load_cfg=None, strict=True, map_location=None):
    infos = super().load(path, load_cfg, strict, map_location)
    if load_cfg is None or load_cfg.get("iteration"):
      self.current_learning_iteration = self.alg.iteration
    return infos

  def get_inference_policy(self, device=None):
    actor = super().get_inference_policy(device)
    actor.use_history = True
    actor.use_estimator = False
    return actor

  def get_policy_export_metadata(self, run_path: str) -> dict[str, list | str | float]:
    env = self.env.unwrapped
    parkour = state(env)
    action = parkour.action_term
    actuator_ids = {actuator.target.rsplit("/", 1)[-1]: actuator.id for actuator in parkour.robot.spec.actuators}
    controls = [actuator_ids[name] for name in action.target_names]
    model = env.sim.mj_model
    return {
      "run_path": run_path,
      "joint_names": action.target_names,
      "joint_stiffness": model.actuator_gainprm[controls, 0].tolist(),
      "joint_damping": (-model.actuator_biasprm[controls, 2]).tolist(),
      "default_joint_pos": parkour.robot.data.default_joint_pos[0, action.target_ids].cpu().tolist(),
      "command_names": list(env.command_manager.active_terms),
      "observation_names": ["teacher"],
      "obs_input": f"float32 [N,{OBS_DIM}] Extreme Parkour teacher observation",
      "action_scale": action.scale[0].cpu().tolist() if isinstance(action.scale, torch.Tensor) else action.scale,
    }
