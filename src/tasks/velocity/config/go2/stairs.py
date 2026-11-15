"""Go2 stairs velocity task configuration."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from src.terrains import stairs_terrain_cfg

from .common import apply_go2_play_cfg, make_go2_common_env_cfg


def unitree_go2_stairs_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the blind stair task with its observation and termination overrides."""
  cfg = make_go2_common_env_cfg()
  if play:
    apply_go2_play_cfg(cfg)

  cfg.terminations.pop("illegal_contact")

  # Stairs require flexible foothold timing instead of a fixed trot phase.
  cfg.rewards.pop("foot_gait")
  cfg.rewards.pop("foot_clearance")
  cfg.rewards["body_orientation_l2"].weight = -0.1
  # Allow climbing motion with less vertical, action-rate, and posture pressure.
  cfg.rewards["track_linear_velocity"].params["vertical_velocity_weight"] = 0.5
  cfg.rewards["action_rate_l2"].weight = -0.03
  cfg.rewards["pose"].weight = 0.5

  cfg.curriculum.pop("command_vel", None)
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.ranges.lin_vel_x = (-1.0, 1.6)
  twist_cmd.ranges.lin_vel_y = (-1.2, 1.2)
  twist_cmd.ranges.ang_vel_z = (-2.0, 2.0)

  del cfg.observations["actor"].terms["phase"]
  del cfg.observations["critic"].terms["phase"]
  del cfg.observations["actor"].terms["height_scan"]
  cfg.observations["actor"].history_length = 3
  cfg.observations["critic"].history_length = 3
  if not play:
    cfg.scene.num_envs = 1024
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.episode_length_s = 8.0
    twist_cmd.resampling_time_range = (8.0, 8.0)

  assert cfg.scene.terrain is not None
  previous = cfg.scene.terrain.terrain_generator
  assert previous is not None
  terrain = stairs_terrain_cfg()
  terrain.curriculum = previous.curriculum
  if play:
    terrain.num_rows = previous.num_rows
  terrain.num_cols = previous.num_cols
  terrain.border_width = previous.border_width
  cfg.scene.terrain.terrain_generator = terrain
  # Stair layouts can exceed Rough's fixed 35-contact initialization limit.
  # Let MuJoCo Warp size the contact buffer from the compiled model/data.
  cfg.sim.nconmax = None
  return cfg
