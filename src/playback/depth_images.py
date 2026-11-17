"""Read-only Viser image panels for the raycast depth camera and Actor input."""

import time

import numpy as np
from mjlab.viewer import ViserPlayViewer

from src.perception.depth_observation import depth_image
from src.perception.instinct_direct_depth import (
  raycast_ranges_to_image_plane,
)


def depth_snapshot(env, env_idx: int, frame_idx: int):
  """Read one environment without advancing sensors, history, or random state."""
  cfg = env.cfg.pb_depth
  metric = raycast_ranges_to_image_plane(
    env.depth_sensor.data.distances[env_idx:env_idx + 1],
    env.depth_runtime.camera,
    invalid_to_max=True,
  )
  raw = (metric[0] / cfg.max_distance).clamp(0, 1).mul(255).round()
  current = env.depth_runtime.processed_frame[env_idx]
  # Read exactly the cached tensor returned to the Actor, including episode delay.
  actor = depth_image(env)[env_idx, frame_idx]
  delay = int(env.depth_runtime.delay_frames[env_idx].item())
  return (
    raw.byte().detach().cpu().numpy().copy(),
    current.detach().cpu().numpy().copy(),
    actor.detach().cpu().numpy().copy(),
    delay,
  )


def display_image(gray: np.ndarray, *, crop=None) -> np.ndarray:
  """Enlarge pixels without smoothing; optionally outline the retained crop."""
  rgb = np.repeat(gray[..., None], 3, axis=-1)
  if crop is not None:
    top, bottom, left, right = crop
    last_row, last_col = gray.shape[0] - bottom - 1, gray.shape[1] - right - 1
    rgb[[top, last_row], left:last_col + 1] = (0, 255, 0)
    rgb[top:last_row + 1, [left, last_col]] = (0, 255, 0)
  scale = max(1, 256 // gray.shape[1])
  return rgb.repeat(scale, axis=0).repeat(scale, axis=1)


class DepthImagePanel:
  def __init__(self, server, env, *, policy_uses_depth=True):
    self.env = env
    self._last_update = -float("inf")
    self._env_idx = None
    self.dirty = True
    cfg = env.cfg.pb_depth
    newest = cfg.num_output_frames - 1
    history_label = "Actor" if policy_uses_depth else "Camera"
    with server.gui.add_folder("Depth images"):
      self.show = server.gui.add_checkbox("Show images", initial_value=True)
      if not policy_uses_depth:
        server.gui.add_markdown("**Viewing only:** this policy does not receive depth images.")
      server.gui.add_markdown(
        f"**Black:** 0 m. **White:** {cfg.max_distance:g} m or no valid hit. "
        "Fixed optical-Z scale; green outline marks the processed crop.\n\n"
        "Full depth is the clean raycast reference. The processed crop includes "
        "configured noise, blur and quantization, before history delay. "
        "History uses the same sampled frames. Pixels are enlarged without smoothing."
      )
      self.frame = server.gui.add_slider(
        f"{history_label} frame (0 oldest, {newest} newest)",
        min=0, max=newest, step=1, initial_value=newest,
      )
      self.status = server.gui.add_markdown("")
      blank = np.zeros((144, 256, 3), dtype=np.uint8)
      full_size = f"{cfg.height}×{cfg.width} H×W"
      crop_size = f"{cfg.output_height}×{cfg.output_width} H×W"
      self.raw = server.gui.add_image(blank, label=f"Current full depth ({full_size})", format="png")
      self.current = server.gui.add_image(blank, label=f"Current processed crop ({crop_size})", format="png")
      self.actor = server.gui.add_image(blank, label=f"{history_label} history frame ({crop_size})", format="png")

    @self.frame.on_update
    def _(_):
      self.dirty = True

    @self.show.on_update
    def _(_):
      for handle in (self.frame, self.status, self.raw, self.current, self.actor):
        handle.visible = self.show.value
      self.dirty = True

  def update(self, env_idx: int, *, force: bool = False):
    if not self.show.value:
      return
    now = time.perf_counter()
    if not (force or self.dirty or env_idx != self._env_idx) and now - self._last_update < 0.1:
      return
    # Clear before reading controls so a concurrent GUI event schedules another refresh.
    self.dirty = False
    frame_idx = int(self.frame.value)
    raw, current, actor, delay = depth_snapshot(self.env, env_idx, frame_idx)
    cfg = self.env.cfg.pb_depth
    self.raw.image = display_image(raw, crop=cfg.crop)
    self.current.image = display_image(current)
    self.actor.image = display_image(actor)
    age = cfg.sampled_ages[frame_idx] + delay
    self.status.content = (
      f"**Environment:** {env_idx} · **Frame:** {frame_idx} · "
      f"**Delay:** {delay} step(s)\n\n"
      f"**Image noise:** {cfg.noise_profile if self.env.depth_runtime.enable_noise else 'off'}\n\n"
      f"Nominal frame age: {age} control steps ({age * self.env.step_dt * 1000:.0f} ms). "
      "After reset, history is filled with the first frame."
    )
    self._env_idx = env_idx
    self._last_update = now


class DepthViserViewer(ViserPlayViewer):
  def __init__(self, *args, show_depth_images=False, policy_uses_depth=True, **kwargs):
    super().__init__(*args, **kwargs)
    self._show_depth_images = show_depth_images
    self._policy_uses_depth = policy_uses_depth
    self._depth_image_panel = None

  def setup(self):
    super().setup()
    if self._show_depth_images:
      self._depth_image_panel = DepthImagePanel(
        self._server, self.env.unwrapped, policy_uses_depth=self._policy_uses_depth,
      )
      with self._sim_lock:
        self._depth_image_panel.update(self._scene.env_idx, force=True)

  def _update_camera_feeds(self, sim, has_pending_updates):
    super()._update_camera_feeds(sim, has_pending_updates)
    panel = self._depth_image_panel
    if panel is not None and (
      panel.dirty or self._should_update_cameras(self._is_paused, has_pending_updates)
    ):
      with self._sim_lock:
        panel.update(self._scene.env_idx, force=self._is_paused and has_pending_updates)
