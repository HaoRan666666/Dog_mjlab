"""Standalone Stones Teacher with the existing Parkour PPO and Go2 controls."""

from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, MetricsTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from src.tasks.extreme_parkour.config import gap_teacher_env_cfg, gap_teacher_runner_cfg
from src.tasks.extreme_parkour.mdp import FOOT_GEOMS, NONFOOT_GEOMS
from src.terrains.extreme_parkour_stones import StonesLayout, original_target, parkour_stones_terrain_cfg

from . import mdp

TASK_ID = "Unitree-Go2-Extreme-Parkour-Stones-Teacher"


def stones_teacher_env_cfg(
  *, play: bool = False, curriculum: bool | None = None,
  target: StonesLayout = original_target, columns: int = 1,
) -> ManagerBasedRlEnvCfg:
  if curriculum is None:
    curriculum = not play
  cfg = gap_teacher_env_cfg(play=play, columns=1)
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = parkour_stones_terrain_cfg(
    curriculum=curriculum, target=target, columns=columns,
  )
  cfg.scene.terrain.max_init_terrain_level = 0
  feet, body = cfg.scene.sensors
  body = replace(body, primary=replace(body.primary, pattern=(*NONFOOT_GEOMS, ".*_hip_collision")))
  cfg.scene.sensors = (feet, body, ContactSensorCfg(
    name="stones_top",
    primary=ContactMatch(mode="geom", entity="robot", pattern=FOOT_GEOMS),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force", "pos", "normal"), reduce="maxforce", num_slots=mdp.CONTACT_SLOTS,
  ))
  cfg.episode_length_s = 16.0
  cfg.commands = {"parkour": mdp.StonesCommandCfg(debug_vis=play)}
  cfg.terminations = {
    "fall_or_leave_course": TerminationTermCfg(func=mdp.fall_or_leave_course),
    "finish_course": TerminationTermCfg(func=mdp.finish_course, time_out=True),
    "course_timeout": TerminationTermCfg(func=mdp.course_timeout, time_out=True),
  }
  cfg.rewards = {
    "parkour": RewardTermCfg(func=mdp.total_reward, weight=1.0, params={
      "weights": {"motion": 1.0, "illegal_body_contact": -0.015, "fall": -0.25, "feet_edge": -1.0},
    }),
  }
  cfg.curriculum = {"stones": CurriculumTermCfg(func=mdp.curriculum)} if curriculum else {}
  cfg.metrics["stones_floor_contact"] = MetricsTermCfg(func=mdp.record_floor_contact, per_substep=True)
  return cfg


def stones_teacher_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = gap_teacher_runner_cfg()
  return replace(
    cfg, experiment_name="go2_extreme_parkour_stones_teacher",
    algorithm=replace(cfg.algorithm, class_name="src.tasks.extreme_parkour.stones.rl:StonesPPO"),
  )
