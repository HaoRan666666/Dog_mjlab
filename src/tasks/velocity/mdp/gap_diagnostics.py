"""Gap episode statistics and numerical fault snapshots via MJLab recorders."""

from pathlib import Path
import tempfile

import mujoco
import torch

from mjlab.managers.recorder_manager import RecorderTerm

from src.terrains.gap import GAP_LEVEL_WIDTHS
from .gap_navigation import BOTTOM_TERM, gap_goal, success_flag

OUTCOMES = ("success", "bottom_contact", "fell_over", "timeout")


def gap_outcome(env):
  """Return one outcome per environment that completed a step with done=True."""
  manager = env.termination_manager
  result = torch.full_like(manager.time_outs, len(OUTCOMES) - 1, dtype=torch.long)
  result.masked_fill_(manager.get_term("fell_over"), 2)
  result.masked_fill_(manager.get_term(BOTTOM_TERM), 1)
  result.masked_fill_(success_flag(env), 0)
  return result


class GapEpisodeRecorder(RecorderTerm):
  """Log cumulative statistics with one equal contribution per finished episode."""

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.counts = torch.zeros(len(OUTCOMES), dtype=torch.long, device=self.device)
    self.width_counts = torch.zeros(len(GAP_LEVEL_WIDTHS), dtype=torch.long, device=self.device)
    self.width_edges = torch.tensor([hi for _, hi in GAP_LEVEL_WIDTHS[:-1]], device=self.device)
    self.width_sum = torch.zeros((), device=self.device)
    self.impact_sum = torch.zeros_like(self.width_sum)
    self.completed_episodes = None

  def record_pre_reset(self, env_ids):
    goal = gap_goal(self._env)
    widths = goal.gap_width[env_ids]
    impacts = goal.peak_landing_force[env_ids]
    outcomes = gap_outcome(self._env)[env_ids]
    self.completed_episodes = {
      "outcome": outcomes,
      "width_m": widths,
      "landing_peak_n": impacts,
      "duration_s": self._env.episode_length_buf[env_ids] * self._env.step_dt,
    }
    self.width_sum += widths.sum()
    self.impact_sum += impacts.sum()
    self.counts += outcomes.bincount(minlength=len(OUTCOMES))
    self.width_counts += torch.bucketize(widths, self.width_edges).bincount(
      minlength=len(GAP_LEVEL_WIDTHS)
    )

  def record_post_step(self):
    goal = gap_goal(self._env)
    total = self.counts.sum()
    denom = total.clamp_min(1)
    self._env.extras["gap_episodes"] = self.completed_episodes
    self.completed_episodes = None
    log = {}
    self._env.extras["gap_summary"] = log
    log["Gap/episodes_completed"] = total.float()
    log["Gap/curriculum_level_mean"] = goal.terrain.terrain_levels.float().mean()
    log["Gap/width_mean_m"] = self.width_sum / denom
    log["Gap/landing_peak_mean_n"] = self.impact_sum / denom
    fractions = self.counts / denom
    for index, name in enumerate(OUTCOMES):
      log[f"Gap/{name}_rate"] = fractions[index]
    bins = self.width_counts / denom
    for index, (lo, hi) in enumerate(GAP_LEVEL_WIDTHS):
      log[f"Gap_Width/{lo:.2f}-{hi:.2f}m"] = bins[index]


class GapFiniteRecorder(RecorderTerm):
  """Stop on nonfinite rollout values and save a bounded replay snapshot."""

  def record_pre_reset(self, env_ids):
    self._check("before_auto_reset", env_ids, rewards=True)

  def record_post_reset(self, env_ids):
    self._check("after_reset", env_ids, rewards=False)

  def record_post_step(self):
    self._check("after_step", slice(None), rewards=True)

  def _check(self, stage, env_ids, *, rewards):
    env = self._env
    tensors = {
      "qpos": env.sim.data.qpos,
      "qvel": env.sim.data.qvel,
      "qacc": env.sim.data.qacc,
      "action": env.action_manager.action,
      "actor": env.obs_buf["actor"],
      "critic": env.obs_buf["critic"],
    }
    if rewards:
      tensors["reward"] = env.reward_buf
    invalid = torch.stack([
      ~torch.isfinite(value[env_ids]).reshape(-1, value[0].numel()).all(dim=1)
      for value in tensors.values()
    ]).any(dim=0)
    if not invalid.any():
      return

    bad = invalid.nonzero(as_tuple=True)[0][:5]
    bad_ids = bad if isinstance(env_ids, slice) else env_ids[bad]
    output = save_gap_snapshot(
      env, stage, bad_ids, {name: value[bad_ids].cpu() for name, value in tensors.items()},
    )
    raise FloatingPointError(f"Nonfinite gap rollout at {stage}. Replay snapshot: {output}")


def save_gap_snapshot(env, stage, env_ids, details):
  output_dir = Path(env.cfg.sim.nan_guard.output_dir)
  output_dir.mkdir(parents=True, exist_ok=True)
  output = Path(tempfile.mkdtemp(prefix="gap_nonfinite_", dir=output_dir))
  goal = gap_goal(env)
  torch.save({
    "stage": stage,
    "step": env.common_step_counter,
    "env_ids": env_ids.cpu(),
    "terrain_level": goal.terrain.terrain_levels[env_ids].cpu(),
    "gap_edges_w": goal.edges_w[env_ids].cpu(),
    "goal_w": goal.goal_w[env_ids].cpu(),
    "depth_image": env.obs_buf["depth_image"][env_ids].cpu(),
    "qpos": env.sim.data.qpos[env_ids].cpu(),
    "qvel": env.sim.data.qvel[env_ids].cpu(),
    **details,
  }, output / "transition.pt")
  mujoco.mj_saveModel(env.sim.mj_model, str(output / "model.mjb"), None)
  return output
