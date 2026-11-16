"""Select the depth observation adapter only for visual tasks."""

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg


def make_env(cfg: ManagerBasedRlEnvCfg, device: str, **kwargs) -> ManagerBasedRlEnv:
  from .depth_observation import DepthObservationEnvCfg, DepthObservationEnv

  if isinstance(cfg, DepthObservationEnvCfg):
    return DepthObservationEnv(cfg=cfg, device=device, **kwargs)
  return ManagerBasedRlEnv(cfg=cfg, device=device, **kwargs)
