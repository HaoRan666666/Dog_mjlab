"""Register the standalone Extreme Parkour teacher task."""

from mjlab.tasks.registry import register_mjlab_task

from .config import TASK_ID, gap_teacher_env_cfg, gap_teacher_runner_cfg
from .rl import ParkourRunner

register_mjlab_task(
  task_id=TASK_ID,
  env_cfg=gap_teacher_env_cfg(),
  play_env_cfg=gap_teacher_env_cfg(play=True),
  rl_cfg=gap_teacher_runner_cfg(),
  runner_cls=ParkourRunner,
)
