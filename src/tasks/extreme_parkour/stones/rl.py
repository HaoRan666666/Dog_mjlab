"""Keep Stones checkpoints tied to their task while reusing Parkour PPO."""

from src.tasks.extreme_parkour.rl import ParkourPPO

from .config import TASK_ID


class StonesPPO(ParkourPPO):
  def process_env_step(self, obs, rewards, dones, extras) -> None:
    super().process_env_step(obs, rewards, dones, extras)
    # RSL-RL 5.2 derives all episode metric names from the first buffered log.
    # MJLab supplies an empty log on steps without a reset.
    if not extras.get("log"):
      extras.pop("log", None)

  def save(self) -> dict:
    return {**super().save(), "task_id": TASK_ID}

  def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
    if loaded_dict.get("task_id") != TASK_ID:
      raise ValueError("Provide a checkpoint saved by the Stones Teacher.")
    return super().load(loaded_dict, load_cfg, strict)
