"""Nonblocking Linux joystick input for local policy playback."""

import errno
import fcntl
import math
import os
import struct


class LinuxGamepad:
  """Read Xbox-style sticks through /dev/input/js* without extra dependencies."""

  help_text = "Physical gamepad controls velocity. Center sticks to stop."

  def __init__(self, device="/dev/input/js0", deadzone=0.12, axes=None,
               signs=(-1.0, -1.0, -1.0)):
    if not 0 <= deadzone < 1:
      raise ValueError("Gamepad deadzone must be in [0, 1).")
    if len(signs) != 3 or any(s not in (-1, 1) for s in signs):
      raise ValueError("Gamepad signs must be three values, each -1 or 1.")
    self.device = device
    self.deadzone = deadzone
    self.axes = axes
    self.signs = signs
    self.fd = None
    self.values = {}

  def __enter__(self):
    try:
      self.fd = os.open(self.device, os.O_RDONLY | os.O_NONBLOCK)
    except OSError as exc:
      raise RuntimeError(
        f"Cannot open gamepad {self.device}: {exc.strerror}. "
        "Pair the controller on the machine running play.py and check "
        "/dev/input/js* and device read permissions."
      ) from exc
    try:
      count = bytearray(1)
      fcntl.ioctl(self.fd, 0x80016A11, count)  # JSIOCGAXES
      mapping = bytearray(64)
      fcntl.ioctl(self.fd, 0x80406A32, mapping)  # JSIOCGAXMAP
      codes = list(mapping[:count[0]])
      if self.axes is None:
        # Xbox drivers expose either RX/RY or (native Bluetooth HID) Z/RZ
        # for the right stick. Prefer RX; never treat Z as a stick when RX
        # exists, because in that layout Z is usually the left trigger.
        right_x = 3
        if 3 not in codes and 4 not in codes and 2 in codes and 5 in codes:
          right_x = 2
        try:
          self.axes = tuple(codes.index(code) for code in (1, 0, right_x))
        except ValueError as exc:
          raise ValueError(
            f"Cannot identify Xbox stick axes; device axis codes={codes}. "
            "Pass --gamepad-axes VX VY YAW "
            "with the three joystick axis indices."
          ) from exc
      if len(self.axes) != 3 or any(i < 0 or i >= count[0] for i in self.axes):
        raise ValueError(f"Invalid gamepad axes {self.axes}; device has {count[0]} axes.")
      print(f"[INFO]: Gamepad {self.device}, axis codes={codes}, "
            f"axes (vx, vy, yaw)={self.axes}")
      return self
    except BaseException:
      self.close()
      raise

  def close(self):
    if self.fd is not None:
      os.close(self.fd)
      self.fd = None
    self.values.clear()

  def __exit__(self, *_):
    self.close()

  def read(self):
    """Return normalized vx/vy/yaw; latch zero after device disconnect."""
    if self.fd is None:
      return (0.0, 0.0, 0.0)
    while True:
      try:
        event = os.read(self.fd, 8)
        if len(event) != 8:
          raise OSError(errno.ENODEV, "Joystick disconnected")
      except BlockingIOError:
        break
      except OSError as exc:
        self.close()
        print(f"[WARN]: Gamepad disconnected ({exc}); velocity command is zero. "
              "Reconnect and restart playback to resume gamepad control.")
        return (0.0, 0.0, 0.0)
      _, value, kind, number = struct.unpack("=IhBB", event)
      if kind & 0x02:  # Includes JS_EVENT_INIT axis events.
        self.values[number] = max(-1.0, min(1.0, value / 32767.0))
    result = []
    for axis, sign in zip(self.axes, self.signs):
      value = self.values.get(axis, 0.0) * sign
      magnitude = max(0.0, (abs(value) - self.deadzone) / (1 - self.deadzone))
      result.append(math.copysign(magnitude, value))
    return tuple(result)


def scale_velocity(values, ranges, speed_scale=1.0):
  """Respect both positive and negative training limits, including asymmetry."""
  return tuple(speed_scale * value * (high if value >= 0 else -low)
               for value, (low, high) in zip(values, ranges))
