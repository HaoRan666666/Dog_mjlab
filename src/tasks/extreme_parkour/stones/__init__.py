"""Register the stepping-stones Teacher through the existing task discovery."""

from mjlab.tasks.registry import register_mjlab_task

from src.tasks.extreme_parkour.rl import ParkourRunner

from .config import TASK_ID, stones_teacher_env_cfg, stones_teacher_runner_cfg

register_mjlab_task(
  task_id=TASK_ID,
  env_cfg=stones_teacher_env_cfg(),
  play_env_cfg=stones_teacher_env_cfg(play=True),
  rl_cfg=stones_teacher_runner_cfg(),
  runner_cls=ParkourRunner,
)
