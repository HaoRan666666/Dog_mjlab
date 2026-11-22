"""The released Extreme Parkour `parkour_gap` height grid and waypoints.

Adapted from Cheng, Shi et al., extreme-parkour d2ffe27, terrain.py.
See docs/third_party/Extreme-Parkour-LICENSE.txt for upstream terms.
"""

from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeneratorCfg,
  TerrainGeometry,
  TerrainOutput,
)
from scipy.ndimage import binary_dilation

HORIZONTAL_SCALE = 0.05
VERTICAL_SCALE = 0.005
TILE_SIZE = (18.0, 4.0)
BORDER = 5.0
LEVELS = 10
COLUMNS = 40
NUM_GAPS = 6
NUM_GOALS = NUM_GAPS + 2


@dataclass
class GapCourse:
  heights: np.ndarray
  waypoints: np.ndarray
  gaps: np.ndarray


def parkour_gap_terrain(difficulty: float, rng: np.random.Generator) -> GapCourse:
  """Generate the official gap layout with flat platforms and pit bottoms."""
  dx, dz = HORIZONTAL_SCALE, VERTICAL_SCALE
  nx, ny = (int(length / dx) for length in TILE_SIZE)
  middle = ny // 2
  heights = np.zeros((nx, ny), dtype=np.int16)
  goals = np.zeros((NUM_GOALS, 2))
  gaps = np.zeros((NUM_GAPS, 2))
  platform = round(2.5 / dx)
  depth = -round(rng.uniform(0.2, 1.0) / dz)
  half_valid = round(rng.uniform(0.6, 1.2) / dx)
  gap = round((0.1 + 0.7 * difficulty) / dx)
  spacing = (round(0.8 / dx) + gap, round(1.5 / dx) + gap)
  center = platform
  goals[0] = (platform - 1, middle)
  for index in range(NUM_GAPS):
    previous_center = center
    distance = rng.integers(*spacing)
    center += distance
    y = middle + rng.integers(round(-0.4 / dx), round(0.4 / dx))
    near, far = center - gap // 2, center + gap // 2
    heights[near:far, :] = depth
    heights[previous_center:center, :y - half_valid] = depth
    heights[previous_center:center, y + half_valid:] = depth
    goals[index + 1] = (center - distance // 2, y)
    gaps[index] = (near, far)
  final_x = center + rng.integers(*spacing)
  if final_x > nx:
    final_x = nx - 0.5 // dx
  goals[-1] = (final_x, middle)

  pad = int(0.1 // dx)
  heights[:pad, :] = heights[-pad:, :] = 0
  heights[:, :pad] = heights[:, -pad:] = 0

  return GapCourse(heights, goals * dx, gaps * dx)


def x_edge_mask(raw: np.ndarray) -> np.ndarray:
  """Official slope-correction x mask, dilated by one x cell (5 cm)."""
  steep = np.diff(raw, axis=0)
  threshold = 1.5 * HORIZONTAL_SCALE / VERTICAL_SCALE
  moves = np.zeros(raw.shape, dtype=np.int8)
  moves[:-1] += steep > threshold
  moves[1:] -= -steep > threshold
  return binary_dilation(moves != 0, structure=np.ones((3, 1), dtype=bool))


def course_name(row: int, column: int) -> str:
  return f"parkour_gap_{column}_{row}"


def _sample_course(level: int, rng: np.random.Generator) -> GapCourse:
  # Keep the random draws from before the platforms and pit bottoms were flattened.
  legacy_amplitude = rng.uniform(0.02, 0.06)
  course = parkour_gap_terrain(level / (LEVELS - 1), rng)
  legacy_bound = int(legacy_amplitude / VERTICAL_SCALE)
  legacy_shape = tuple(int(length / 0.075) for length in TILE_SIZE)
  rng.integers(0, 2 * legacy_bound + 1, size=legacy_shape)
  return course


@dataclass(kw_only=True)
class ParkourGapTerrainCfg(SubTerrainCfg):
  column: int = 0
  fixed_level: int | None = None

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    # MJLab jitters difficulty within each row. Recover the row and use the
    # original endpoint schedule including difficulty=0 and difficulty=1.
    level = min(int(difficulty * LEVELS), LEVELS - 1)
    if self.fixed_level is not None:
      level = self.fixed_level
      # Replay the preceding draws in the playback column without building their heightfields.
      for previous_level in range(level):
        _sample_course(previous_level, rng)
        rng.uniform()  # MJLab's row difficulty jitter.
    name = course_name(level, self.column)
    course = _sample_course(level, rng)
    # Native MuJoCo arrays are [y, x], whereas the released grid is [x, y].
    # Repeat the last sample to fill the 18 x 4 m tile at the original spacing.
    heights = np.pad(course.heights.T, ((0, 1), (0, 1)), mode="edge") * VERTICAL_SCALE
    minimum = float(heights.min())
    elevation = float(heights.max()) - minimum
    field = spec.add_hfield(
      name=name,
      size=[TILE_SIZE[0] / 2, TILE_SIZE[1] / 2, elevation, 0.1],
      nrow=heights.shape[0],
      ncol=heights.shape[1],
      userdata=((heights - minimum) / elevation).astype(np.float32).ravel().tolist(),
    )
    geom = spec.body("terrain").add_geom(
      name=name, type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name,
      pos=(*field.size[:2], minimum), friction=(1.0, 0.0, 0.0),
    )
    meta = np.concatenate((course.waypoints.ravel(), course.gaps.ravel()))
    spec.add_numeric(name=name, data=meta.tolist(), size=meta.size)
    return TerrainOutput(np.array([1.0, TILE_SIZE[1] / 2, 0.0]), [TerrainGeometry(geom, field)])


def parkour_gap_terrain_cfg(
  columns: int = COLUMNS, seed: int | None = None, *, fixed_level: int | None = None,
) -> TerrainGeneratorCfg:
  if fixed_level is not None:
    columns = 1
  return TerrainGeneratorCfg(
    seed=seed, size=TILE_SIZE, curriculum=True,
    num_rows=LEVELS if fixed_level is None else 1, num_cols=columns,
    border_width=BORDER, add_lights=False, color_scheme="none",
    sub_terrains={
      f"parkour_gap_{c}": ParkourGapTerrainCfg(column=c, fixed_level=fixed_level)
      for c in range(columns)
    },
  )


def read_gap_grid(
  model: mujoco.MjModel, columns: int, *, fixed_level: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Recover the released raw grid and world-frame metadata from the scene."""
  nx, ny = (int(length / HORIZONTAL_SCALE) for length in TILE_SIZE)
  border = int(BORDER / HORIZONTAL_SCALE)
  levels = range(LEVELS) if fixed_level is None else (fixed_level,)
  rows = len(levels)
  raw = np.zeros((rows * nx + 2 * border, columns * ny + 2 * border), dtype=np.int16)
  goals = np.zeros((rows, columns, NUM_GOALS, 2), dtype=np.float32)
  gaps = np.zeros((rows, columns, NUM_GAPS, 2), dtype=np.float32)
  geoms = {
    model.geom_dataid[i]: model.geom(i)
    for i in np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_HFIELD)
  }
  for column in range(columns):
    for row, level in enumerate(levels):
      name = course_name(level, column)
      field, meta = model.hfield(name), model.numeric(name)
      geom = geoms[field.id]
      local_origin = geom.pos[:2] - np.array(TILE_SIZE) / 2
      values = field.data.reshape(ny + 1, nx + 1)[:ny, :nx].T
      x0, y0 = border + row * nx, border + column * ny
      raw[x0:x0 + nx, y0:y0 + ny] = np.rint((values * field.size[2] + geom.pos[2]) / VERTICAL_SCALE)
      goals[row, column] = meta.data[:NUM_GOALS * 2].reshape(NUM_GOALS, 2) + local_origin
      gaps[row, column] = meta.data[NUM_GOALS * 2:].reshape(NUM_GAPS, 2) + local_origin[0]
  return raw, goals, gaps
