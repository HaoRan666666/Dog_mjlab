"""Third-person depth scan overlay using the actual randomized world rays."""

import time

import numpy as np
import torch

from src.playback.depth_images import DepthViserViewer

from src.perception.depth_camera import optical_rays_from_intrinsics


class DepthScanViserViewer(DepthViserViewer):
  def setup(self):
    self._show_depth_scan = True
    camera = self.env.unwrapped.depth_runtime.camera
    optical = optical_rays_from_intrinsics(camera, device="cpu", dtype=torch.float32)
    self._depth_ray_limits = camera.max_range / optical[..., 2].numpy()
    super().setup()
    with self._server.gui.add_folder("Depth scan"):
      toggle = self._server.gui.add_checkbox("Show scan", initial_value=True)
      self._server.gui.add_markdown(
        "**Blue:** full camera view. **Green:** crop retained by Actor.\n\n"
        "Lines and dots sample every 4 pixels. **Red:** no hit within optical depth range. "
        "**Orange:** camera origin. Wire outlines show the far plane, even behind obstacles.\n\n"
        "Rays show the selected environment's current camera pose. "
        "The Actor can receive delayed depth frames."
      )

    @toggle.on_update
    def _toggle(_):
      self._show_depth_scan = toggle.value
      self._scene.request_update()

  def _queue_debug_visualizers(self):
    # Keep clearing and adding all overlays atomic with the scene update thread.
    start = time.perf_counter()
    with self._sim_lock:
      if self._debug_overlays:
        self._debug_overlays.queue()
      if self._show_depth_scan and self._scene.debug_visualization_enabled:
        self._queue_depth_scan()
    self._debug_queue_last_ms = (time.perf_counter() - start) * 1000.0

  def _queue_depth_scan(self):
    env = self.env.unwrapped
    sensor = env.depth_sensor
    cfg = env.cfg.pb_depth
    h, w = cfg.height, cfg.width
    idx = self._scene.env_idx
    # These are the post-installation-randomization rays sent to MuJoCo-Warp.
    origins = sensor._cached_world_origins[idx].reshape(h, w, 3).detach().cpu().numpy()
    directions = sensor._cached_world_rays[idx].reshape(h, w, 3).detach().cpu().numpy()
    distances = sensor.data.distances[idx].reshape(h, w).detach().cpu().numpy()
    far = origins + directions * self._depth_ray_limits[..., None]
    top, bottom, left, right = cfg.crop
    last_row, last_col = h - bottom - 1, w - right - 1
    blue, green = (0.2, 0.55, 1.0, 0.65), (0.1, 1.0, 0.25, 0.8)

    # Border pixel centers bound the actual sampled rays (not a nominal mount).
    for corners, color in (
      (((0, 0), (0, w-1), (h-1, w-1), (h-1, 0)), blue),
      (((top, left), (top, last_col), (last_row, last_col), (last_row, left)), green),
    ):
      for i, pixel in enumerate(corners):
        self._scene.add_arrow(origins[pixel], far[pixel], color, width=0.003)
        self._scene.add_arrow(far[pixel], far[corners[(i+1) % 4]], color, width=0.003)

    rows = sorted(set(range(0, h, 4)) | {h-1, top, last_row})
    cols = sorted(set(range(0, w, 4)) | {w-1, left, last_col})
    for row in rows:
      for col in cols:
        distance = distances[row, col]
        hit = np.isfinite(distance) and 0 <= distance <= self._depth_ray_limits[row, col]
        kept = top <= row <= last_row and left <= col <= last_col
        color = (green if kept else blue) if hit else (1.0, 0.2, 0.15, 0.25)
        end = origins[row, col] + directions[row, col] * distance if hit else far[row, col]
        self._scene.add_arrow(origins[row, col], end, color, width=0.001)
        if hit:
          self._scene.add_sphere(end, radius=0.006, color=color)
    self._scene.add_sphere(origins[0, 0], radius=0.015, color=(1.0, 0.55, 0.0, 1.0))
