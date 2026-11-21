"""Evaluate a Go2 gap-crossing checkpoint independently on fixed terrain levels."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import torch
import tyro

from mjlab.managers.recorder_manager import RecorderTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

from src.perception import make_env
from src.tasks.velocity.config.go2.gap_crossing_depth import GAP_TASK_ID
from src.tasks.velocity.mdp.gap_diagnostics import OUTCOMES, GapEpisodeRecorder
from src.tasks.velocity.mdp.gap_navigation import gap_goal
from src.terrains.gap import GAP_LEVEL_WIDTHS


@dataclass(frozen=True)
class EvalConfig:
  checkpoint_file: Path
  levels: tuple[int, ...] = tuple(range(len(GAP_LEVEL_WIDTHS)))
  episodes_per_level: int = 64
  num_envs: int = 16
  device: str | None = None
  seed: int = 42
  terrain_seed: int = 42
  depth_noise: bool = True
  output: Path | None = None


@torch.inference_mode()
def evaluate(cfg: EvalConfig):
  if not cfg.checkpoint_file.is_file():
    raise FileNotFoundError(cfg.checkpoint_file)
  if not cfg.levels or len(set(cfg.levels)) != len(cfg.levels):
    raise ValueError("Select one or more distinct levels.")
  if any(level not in range(len(GAP_LEVEL_WIDTHS)) for level in cfg.levels):
    raise ValueError("Levels must be in [0, 9].")
  if cfg.num_envs < 1 or cfg.episodes_per_level < 1:
    raise ValueError("num_envs and episodes_per_level must be positive.")

  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  env_cfg = load_env_cfg(GAP_TASK_ID, play=True)
  env_cfg.episode_length_s = load_env_cfg(GAP_TASK_ID).episode_length_s
  env_cfg.scene.num_envs = min(cfg.num_envs, cfg.episodes_per_level)
  env_cfg.seed = cfg.seed
  env_cfg.depth_noise = cfg.depth_noise
  env_cfg.recorders["gap_episodes"] = RecorderTermCfg(func=GapEpisodeRecorder)
  assert env_cfg.scene.terrain is not None and env_cfg.scene.terrain.terrain_generator is not None
  env_cfg.scene.terrain.terrain_generator.seed = cfg.terrain_seed
  agent_cfg = load_rl_cfg(GAP_TASK_ID)

  env = make_env(env_cfg, device=device)
  try:
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(GAP_TASK_ID)
    runner = runner_cls(vec_env, asdict(agent_cfg), device=device)
    runner.load(str(cfg.checkpoint_file), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)
    goal = gap_goal(env)
    result = {"seed": cfg.seed, "terrain_seed": cfg.terrain_seed, "depth_noise": cfg.depth_noise,
              "checkpoint": str(cfg.checkpoint_file), "levels": []}
    for level in cfg.levels:
      goal.terrain.terrain_levels.fill_(level)
      obs, _ = vec_env.reset()
      episodes = []
      while len(episodes) < cfg.episodes_per_level:
        obs, _, dones, extras = vec_env.step(policy(obs))
        policy.reset(dones)
        completed = extras["gap_episodes"]
        if completed is None:
          continue
        remaining = cfg.episodes_per_level - len(episodes)
        keys = tuple(completed)
        for values in zip(*(completed[key][:remaining].tolist() for key in keys), strict=True):
          episode = dict(zip(keys, values, strict=True))
          episode["outcome"] = OUTCOMES[episode["outcome"]]
          episodes.append(episode)
      counts = {name: sum(ep["outcome"] == name for ep in episodes) for name in OUTCOMES}
      summary = {
        "level": level,
        "success_rate": counts["success"] / len(episodes),
        "outcomes": counts,
        "landing_peak_mean_n": sum(ep["landing_peak_n"] for ep in episodes) / len(episodes),
      }
      print(json.dumps(summary, ensure_ascii=False))
      result["levels"].append({**summary, "episodes": episodes})
    if cfg.output is not None:
      cfg.output.parent.mkdir(parents=True, exist_ok=True)
      cfg.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result
  finally:
    env.close()


if __name__ == "__main__":
  evaluate(tyro.cli(EvalConfig))
