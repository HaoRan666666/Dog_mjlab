"""Go2 rough-terrain velocity task configuration."""

from mjlab.envs import ManagerBasedRlEnvCfg

from .common import apply_go2_play_cfg, make_go2_common_env_cfg


def unitree_go2_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the rough task from independent Go2 defaults."""
  cfg = make_go2_common_env_cfg()
  # MuJoCo 3.8 MULTICCD can exceed the old fixed 35-contact initial buffer.
  # Size storage from the compiled model/data without changing collision rules.
  cfg.sim.nconmax = None
  if play:
    apply_go2_play_cfg(cfg)
  return cfg
