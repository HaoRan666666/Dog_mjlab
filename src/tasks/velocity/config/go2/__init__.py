from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner
from src.tasks.velocity.rl.gap_runner import GapCrossingRunner

from .flat import unitree_go2_flat_env_cfg
from .gap_crossing_depth import (
  GAP_TASK_ID,
  unitree_go2_gap_crossing_depth_env_cfg,
  unitree_go2_gap_crossing_depth_runner_cfg,
)
from .rough import unitree_go2_rough_env_cfg
from .stairs import unitree_go2_stairs_env_cfg
from .rl_cfg import unitree_go2_ppo_runner_cfg
from .stairs_depth import unitree_go2_stairs_depth_env_cfg, unitree_go2_stairs_depth_runner_cfg

register_mjlab_task(
  task_id=GAP_TASK_ID,
  env_cfg=unitree_go2_gap_crossing_depth_env_cfg(),
  play_env_cfg=unitree_go2_gap_crossing_depth_env_cfg(play=True),
  rl_cfg=unitree_go2_gap_crossing_depth_runner_cfg(),
  runner_cls=GapCrossingRunner,
)

register_mjlab_task(
  task_id="Unitree-Go2-Stairs-Depth",
  env_cfg=unitree_go2_stairs_depth_env_cfg(),
  play_env_cfg=unitree_go2_stairs_depth_env_cfg(play=True),
  rl_cfg=unitree_go2_stairs_depth_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-Go2-Stairs",
  env_cfg=unitree_go2_stairs_env_cfg(),
  play_env_cfg=unitree_go2_stairs_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg("go2_stairs"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-Go2-Rough",
  env_cfg=unitree_go2_rough_env_cfg(),
  play_env_cfg=unitree_go2_rough_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg("go2_rough"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-Go2-Flat",
  env_cfg=unitree_go2_flat_env_cfg(),
  play_env_cfg=unitree_go2_flat_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg("go2_flat"),
  runner_cls=VelocityOnPolicyRunner,
)
