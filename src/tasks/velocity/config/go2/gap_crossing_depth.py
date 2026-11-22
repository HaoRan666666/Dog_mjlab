"""Independent goal-navigation task derived from Go2 Stairs-Depth."""

from dataclasses import replace

from mjlab.envs import mdp as env_mdp
from mjlab.managers import CurriculumTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.recorder_manager import RecorderTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity.mdp import illegal_contact
from mjlab.utils.lab_api.math import quat_from_matrix

from src.perception.depth_camera import torso_from_optical_rotation
from src.tasks.velocity.mdp import gap_navigation as gap
from src.tasks.velocity.mdp.gap_curriculum import GAP_CURRICULUM_TERM, GapTerrainCurriculum
from src.tasks.velocity.mdp.gap_diagnostics import GapEpisodeRecorder, GapFiniteRecorder
from src.terrains.gap import GAP_BOTTOM_GEOM, GAP_SPAWN, gap_terrain_cfg

from .stairs_depth import unitree_go2_stairs_depth_env_cfg, unitree_go2_stairs_depth_runner_cfg

GAP_TASK_ID = "Unitree-Go2-Gap-Crossing-Depth"


def unitree_go2_gap_crossing_depth_env_cfg(play: bool = False):
  cfg = unitree_go2_stairs_depth_env_cfg(play)
  mount_rotation = torso_from_optical_rotation(35.0).float()
  mount_quat_xyzw = quat_from_matrix(mount_rotation)[[1, 2, 3, 0]].tolist()
  cfg.pb_depth = replace(cfg.pb_depth, optical_quat_torso_xyzw=tuple(mount_quat_xyzw))
  cfg.scene.num_envs = 1 if play else 128
  terrain = cfg.scene.terrain
  assert terrain is not None
  terrain.terrain_generator = gap_terrain_cfg()
  terrain.max_init_terrain_level = 2
  cfg.curriculum = {} if play else {
    GAP_CURRICULUM_TERM: CurriculumTermCfg(func=GapTerrainCurriculum),
  }

  cfg.commands[gap.GOAL_COMMAND] = gap.GapGoalCommandCfg(debug_vis=play)
  cfg.events.pop("randomize_terrain", None)
  cfg.events = {
    "sample_gap_variant": EventTermCfg(func=gap.sample_gap_variant, mode="reset"),
    **cfg.events,
  }
  cfg.events["reset_base"] = EventTermCfg(
    func=env_mdp.reset_root_state_from_flat_patches,
    mode="reset",
    params={
      "patch_name": GAP_SPAWN,
      "pose_range": {"x": (-1.30, -0.75), "y": (-0.26, 0.26), "yaw": (-0.18, 0.18)},
    },
  )

  # Keep the original critic's contact sensor and add task-specific filters.
  feet = next(sensor for sensor in cfg.scene.sensors if sensor.name == gap.FEET_CONTACT_SENSOR)
  assert isinstance(feet, ContactSensorCfg)
  feet.history_length = cfg.decimation
  body_contact = ContactSensorCfg(
    name="body_ground_touch",
    primary=ContactMatch(mode="body", pattern="base_link", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="maxforce",
    history_length=cfg.decimation,
  )
  cfg.scene.sensors += (
    ContactSensorCfg(
      name=gap.BOTTOM_CONTACT_SENSOR,
      primary=feet.primary,
      secondary=ContactMatch(mode="geom", pattern=GAP_BOTTOM_GEOM),
      fields=("found", "force"),
      reduce="maxforce",
      history_length=cfg.decimation,
    ),
    body_contact,
  )
  cfg.terminations.update({
    gap.BOTTOM_TERM: TerminationTermCfg(func=gap.gap_bottom_contact),
    gap.SUCCESS_TERM: TerminationTermCfg(func=gap.gap_success),
  })

  for name in ("track_linear_velocity", "track_angular_velocity", "pose", "stand_still"):
    del cfg.rewards[name]
  cfg.rewards["is_terminated"].func = gap.failure_penalty
  cfg.rewards["soft_landing"].params.pop("command_name")
  cfg.rewards["foot_slip"].params["command_threshold"] = 0.0
  cfg.rewards.update({
    "goal_progress": RewardTermCfg(func=gap.goal_progress, weight=2.0),
    "edge_clearance": RewardTermCfg(func=gap.edge_clearance_cost, weight=-0.25),
    "stable_landing": RewardTermCfg(func=gap.stable_landing_bonus, weight=50.0),
    "body_ground_contact": RewardTermCfg(
      func=illegal_contact, weight=-3.0, params={"sensor_name": body_contact.name},
    ),
    "gap_success": RewardTermCfg(func=gap.success_bonus, weight=500.0),
    "joint_torques_l2": RewardTermCfg(func=env_mdp.joint_torques_l2, weight=-2.0e-5),
  })
  del cfg.metrics["commanded_planar_speed"]
  cfg.metrics["gap_landing_peak_n"] = MetricsTermCfg(func=gap.gap_landing_peak, reduce="last")
  cfg.sim.nan_guard.output_dir = "/tmp/mjlab/gap_crossing_nan"
  cfg.recorders["gap_finite"] = RecorderTermCfg(func=GapFiniteRecorder)
  if not play:
    cfg.recorders["gap_episodes"] = RecorderTermCfg(func=GapEpisodeRecorder)
  return cfg


def unitree_go2_gap_crossing_depth_runner_cfg():
  cfg = unitree_go2_stairs_depth_runner_cfg()
  cfg.experiment_name = "go2_gap_crossing_depth"
  return cfg
