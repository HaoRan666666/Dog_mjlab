"""Retain the Stairs PPO loop and add gap-specific logging and loss checks."""

import math

import torch

from rsl_rl.utils.logger import Logger

from src.tasks.velocity.mdp.gap_diagnostics import save_gap_snapshot

from .runner import VelocityOnPolicyRunner


class GapLogger(Logger):
  def __init__(self, env, alg, **kwargs):
    super().__init__(**kwargs)
    self.env = env
    self.alg = alg
    # The installed RSL-RL package can live inside another worktree.
    self.git_status_repos.clear()

  def log(self, *, it, loss_dict, **kwargs):
    if not all(math.isfinite(value) for value in loss_dict.values()):
      env = self.env.unwrapped
      ids = torch.arange(min(5, env.num_envs), device=env.device)
      path = save_gap_snapshot(env, "ppo_update", ids, {"iteration": it, "losses": loss_dict})
      torch.save(self.alg.save(), path / "ppo.pt")
      raise FloatingPointError(f"Nonfinite gap PPO loss. Replay snapshot: {path}")

    # Use the latest cumulative values, weighted by episode rather than by
    # the number of resets or control steps in the logging iteration.
    if self.writer is not None:
      for key, value in self.env.unwrapped.extras.get("gap_summary", {}).items():
        self.writer.add_scalar(key, value.item(), it)
    super().log(it=it, loss_dict=loss_dict, **kwargs)


class GapCrossingRunner(VelocityOnPolicyRunner):
  def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
    super().__init__(env, train_cfg, log_dir, device)
    self.logger = GapLogger(
      env, self.alg, log_dir=log_dir, cfg=self.cfg, env_cfg=env.cfg, num_envs=env.num_envs,
      is_distributed=self.is_distributed, gpu_world_size=self.gpu_world_size,
      gpu_global_rank=self.gpu_global_rank, device=self.device,
    )
