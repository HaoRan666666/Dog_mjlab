"""Focused local keyboard input for either playback viewer."""


class KeyboardController:
  """Pump a small Tk window from the playback thread; never capture global keys."""

  help_text = (
    "Focus the Keyboard control window. W/S: forward/back; A/D: left/right; "
    "Q/E: turn left/right. Release keys to stop; Space stops all axes. "
    "Losing focus or closing the control window stops the velocity command."
  )
  _keys = frozenset("wasdqe")

  def __init__(self):
    self._window = None
    self._pressed = set()
    self._blocked = set()
    self._pending_releases = {}

  def __enter__(self):
    try:
      import tkinter as tk
      self._window = tk.Tk()
    except ImportError as exc:
      raise RuntimeError(
        "Keyboard control requires Tk and a local graphical display on the "
        "computer running play.py. Install python3-tk if needed."
      ) from exc
    except tk.TclError as exc:
      raise RuntimeError(
        "Cannot open the keyboard control window. Run play.py in a graphical "
        "desktop session (DISPLAY must be available)."
      ) from exc
    try:
      window = self._window
      window.title("Go2 · Keyboard control")
      window.geometry("480x230")
      window.resizable(False, False)
      tk.Label(window, text="Keyboard control", font=("sans-serif", 16, "bold")).pack(pady=10)
      tk.Label(
        window,
        text="W / S   Forward / Back\nA / D   Left / Right\nQ / E   Turn left / right\n\n"
             "Hold keys to move · Space to stop\nKeep this window focused; release or unfocus to stop.",
        font=("sans-serif", 12),
      ).pack()
      window.bind("<KeyPress>", self._on_press)
      window.bind("<KeyRelease>", self._on_release)
      window.bind("<FocusOut>", self._stop)
      window.protocol("WM_DELETE_WINDOW", self.close)
      window.update()
      window.focus_force()
      print(f"[INFO]: {self.help_text}")
      return self
    except BaseException:
      self.close()
      raise

  def _on_press(self, event):
    key = event.keysym.lower()
    pending = self._pending_releases.pop(key, None)
    if pending is not None:
      self._window.after_cancel(pending)
    if key in {"space", "escape"}:
      self._stop()
    elif key in self._keys and key not in self._blocked:
      self._pressed.add(key)

  def _on_release(self, event):
    key = event.keysym.lower()
    if key not in self._keys or self._window is None:
      return
    # X11 auto-repeat may emit release/press pairs. Defer the release until idle
    # so the immediately following repeat press can cancel it.
    pending = self._pending_releases.pop(key, None)
    if pending is not None:
      self._window.after_cancel(pending)

    def release():
      self._pressed.discard(key)
      self._blocked.discard(key)
      self._pending_releases.pop(key, None)

    self._pending_releases[key] = self._window.after_idle(release)

  def _stop(self, _event=None):
    self._blocked.update(self._pressed)
    self._pressed.clear()
    if self._window is not None:
      for pending in self._pending_releases.values():
        self._window.after_cancel(pending)
    self._pending_releases.clear()

  def poll(self):
    """Process window events even when policy playback is paused."""
    if self._window is None:
      return
    self._window.update()
    if self._window is None or self._window.focus_displayof() is None:
      self._stop()

  def read(self):
    self.poll()
    return tuple(float((positive in self._pressed) - (negative in self._pressed))
                 for positive, negative in (("w", "s"), ("a", "d"), ("q", "e")))

  def close(self):
    self._stop()
    if self._window is not None:
      window, self._window = self._window, None
      window.destroy()

  def __exit__(self, *_):
    self.close()


def keyboard_viewer_class(base):
  """Keep the local control window responsive during pause in either viewer."""
  class KeyboardViewer(base):
    def __init__(self, *args, keyboard, **kwargs):
      self._keyboard = keyboard
      super().__init__(*args, **kwargs)

    def tick(self):
      self._keyboard.poll()
      if self._is_paused:
        self._keyboard._stop()
      return super().tick()

  return KeyboardViewer
