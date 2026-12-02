"""Gap Teacher registration parameters and course-specific environment terms."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from src.terrains.extreme_parkour_gap import COLUMNS, parkour_gap_terrain_cfg

from ..config import parkour_teacher_env_cfg, parkour_teacher_runner_cfg
from . import mdp

TASK_ID = "Unitree-Go2-Extreme-Parkour-Gap-Teacher"


def gap_teacher_env_cfg(*, play: bool = False, columns: int | None = None) -> ManagerBasedRlEnvCfg:
  if columns is None:
    columns = 1 if play else COLUMNS
  cfg = parkour_teacher_env_cfg(
    play=play, terrain_generator=parkour_gap_terrain_cfg(columns), max_init_terrain_level=5,
    command=mdp.GapCommandCfg(debug_vis=play), episode_length_s=20.0,
  )
  cfg.rewards = {"parkour": RewardTermCfg(func=mdp.total_reward, weight=1.0)}
  cfg.terminations = {
    "pose_or_height": TerminationTermCfg(func=mdp.pose_termination),
    "course_timeout": TerminationTermCfg(func=mdp.course_timeout, time_out=True),
  }
  cfg.curriculum = {"parkour": CurriculumTermCfg(func=mdp.terrain_curriculum)}
  return cfg


def gap_teacher_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return parkour_teacher_runner_cfg("go2_extreme_parkour_gap_teacher")
