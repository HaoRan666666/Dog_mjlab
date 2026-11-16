"""Playback-only velocity commands driven by a physical gamepad."""

from dataclasses import dataclass

from mjlab.managers.command_manager import CommandTerm
from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)

from .gamepad import LinuxGamepad, scale_velocity


class GamepadVelocityCommand(UniformVelocityCommand):
  def _resample_command(self, env_ids):
    # Never sample random velocity or apply random initial robot velocity.
    self._update_command()

  def _update_command(self):
    ranges = self.cfg.ranges
    velocity = scale_velocity(
      self.cfg.gamepad.read(),
      (ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z),
      self.cfg.speed_scale,
    )
    for index, value in enumerate(velocity):
      self.vel_command_b[:, index] = value

  def compute(self, dt):
    # Bypass the parent's Viser slider override and heading/standing logic.
    CommandTerm.compute(self, dt)

  def create_gui(
    self, name, server, get_env_idx, on_change=None, request_action=None
  ):
    # This panel is informational; physical input needs no GUI callbacks.
    with server.gui.add_folder(name.capitalize()):
      server.gui.add_markdown("Physical gamepad controls velocity. Center sticks to stop.")


@dataclass(kw_only=True)
class GamepadVelocityCommandCfg(UniformVelocityCommandCfg):
  gamepad: LinuxGamepad
  speed_scale: float = 1.0

  def build(self, env):
    return GamepadVelocityCommand(self, env)
