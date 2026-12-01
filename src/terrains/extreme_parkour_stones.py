"""Double-row stepping stones with one local geometry definition."""

from dataclasses import dataclass, field, replace
from itertools import combinations
from math import ceil, isfinite
from typing import Literal

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import (
  FlatPatchSamplingCfg, SubTerrainCfg, TerrainGeneratorCfg, TerrainGeometry, TerrainOutput,
)

NUM_STONES = 10
TILE_PADDING = 1.8  # Floor around each course, including the Scandots footprint.
STONE_JITTER_X = 0.05
STONE_JITTER_Y = 0.02
SUPPORT_CENTERS = "stones_support_centers"


@dataclass(frozen=True)
class StonesLayout:
  length: float = 7.9
  width: float = 1.6
  platform_length: float = 2.4
  first_stone_x: float = 2.6
  stone_spacing_x: float = 0.30
  row_offset_y: float = 0.20
  stone_size: tuple[float, float] = (0.20, 0.20)
  support_top_z: float = 0.0
  void_floor_z: float = -0.10
  safety_margin: float = 0.04
  platform_safety_margin: float = 0.02

  @property
  def spawn(self) -> tuple[float, float, float]:
    return self.platform_length / 2, 0.0, self.support_top_z

  @property
  def tile_size(self) -> tuple[float, float]:
    return self.length + 2 * TILE_PADDING, self.width + 2 * TILE_PADDING


@dataclass(frozen=True)
class Support:
  id: int  # 0=start, 1..NUM_STONES=stones in forward order, then finish.
  center: tuple[float, float]
  size: tuple[float, float]
  top_z: float
  safety_margin: float

  @property
  def bounds(self) -> tuple[float, float, float, float]:
    x, y = self.center
    hx, hy = (size / 2 for size in self.size)
    return x - hx, x + hx, y - hy, y + hy

  @property
  def safe_bounds(self) -> tuple[float, float, float, float]:
    x0, x1, y0, y1 = self.bounds
    m = self.safety_margin
    return x0 + m, x1 - m, y0 + m, y1 - m


original_target = StonesLayout()
_LARGE_STONE_END_INSET = 0.02  # Keeps both platforms separate across the full jitter range.
training_curriculum = (
  replace(
    original_target, stone_size=(0.32, 0.32), row_offset_y=0.22,
    first_stone_x=original_target.first_stone_x + _LARGE_STONE_END_INSET,
    stone_spacing_x=original_target.stone_spacing_x - 2 * _LARGE_STONE_END_INSET / (NUM_STONES - 1),
  ),
  replace(original_target, stone_size=(0.29, 0.29), row_offset_y=0.19),
  replace(original_target, stone_size=(0.26, 0.26)),
  replace(original_target, stone_size=(0.23, 0.23)),
  original_target,
)


def course_supports(
  layout: StonesLayout, *, rng: np.random.Generator | None = None,
) -> tuple[Support, ...]:
  indices = np.arange(NUM_STONES)
  x = layout.first_stone_x + indices * layout.stone_spacing_x
  y = (-1) ** indices * layout.row_offset_y
  if rng is not None:
    y *= -1 if rng.integers(2) else 1
    offsets = rng.uniform(
      (-STONE_JITTER_X, -STONE_JITTER_Y), (STONE_JITTER_X, STONE_JITTER_Y), size=(NUM_STONES, 2),
    )
    x += offsets[:, 0]
    y += offsets[:, 1]
  platform_size = layout.platform_length, layout.width
  supports = (
    Support(0, layout.spawn[:2], platform_size, layout.support_top_z, layout.platform_safety_margin),
    *(
      Support(
        i + 1, (float(x[i]), float(y[i])),
        layout.stone_size, layout.support_top_z, layout.safety_margin,
      )
      for i in range(NUM_STONES)
    ),
    Support(
      NUM_STONES + 1, (layout.length - layout.platform_length / 2, 0.0),
      platform_size, layout.support_top_z, layout.platform_safety_margin,
    ),
  )
  if (
    not all(isfinite(x) for x in (
      layout.length, layout.width, layout.platform_length, layout.first_stone_x,
      layout.stone_spacing_x, layout.row_offset_y, *layout.stone_size,
      layout.support_top_z, layout.void_floor_z, layout.safety_margin, layout.platform_safety_margin,
    ))
    or layout.support_top_z <= layout.void_floor_z
    or min(layout.stone_spacing_x, layout.row_offset_y) <= 0
    or min(layout.safety_margin, layout.platform_safety_margin) < 0
    or min(platform_size) <= 2 * layout.platform_safety_margin
    or min(layout.stone_size) <= 2 * layout.safety_margin
  ):
    raise ValueError("Invalid stepping-stone dimensions, heights, or safety margin.")
  for support in supports:
    x0, x1, y0, y1 = support.bounds
    if x0 < -1e-9 or x1 > layout.length + 1e-9 or max(abs(y0), abs(y1)) > layout.width / 2 + 1e-9:
      raise ValueError(f"Support {support.id} extends outside the course.")
  for a, b in combinations(supports, 2):
    ax0, ax1, ay0, ay1 = a.bounds
    bx0, bx1, by0, by1 = b.bounds
    if min(ax1, bx1) >= max(ax0, bx0) - 1e-9 and min(ay1, by1) >= max(ay0, by0) - 1e-9:
      raise ValueError(f"Supports {a.id} and {b.id} touch or overlap.")
  return supports


def course_heightfield(
  layout: StonesLayout, horizontal_scale: float = 0.02, *,
  supports: tuple[Support, ...] | None = None,
) -> np.ndarray:
  """Rasterize local rectangles to MuJoCo's [y, x] vertex grid."""
  if not isfinite(horizontal_scale) or horizontal_scale <= 0:
    raise ValueError("Heightfield resolution must be positive and finite.")
  sx, sy = layout.tile_size
  x = np.linspace(0, sx, ceil(sx / horizontal_scale) + 1) - TILE_PADDING
  y = np.linspace(0, sy, ceil(sy / horizontal_scale) + 1) - sy / 2
  height = np.full((len(y), len(x)), layout.void_floor_z)
  for support in supports if supports is not None else course_supports(layout):
    x0, x1, y0, y1 = support.bounds
    ix = (x >= x0 - 1e-9) & (x <= x1 + 1e-9)
    iy = (y >= y0 - 1e-9) & (y <= y1 + 1e-9)
    height[np.ix_(iy, ix)] = support.top_z
  return height


@dataclass(kw_only=True)
class StonesTerrainCfg(SubTerrainCfg):
  layouts: tuple[StonesLayout, ...] = field(default_factory=lambda: training_curriculum)
  backend: Literal["box", "heightfield"] = "box"
  horizontal_scale: float = 0.02
  flat_patch_sampling: dict[str, FlatPatchSamplingCfg] = field(default_factory=lambda: {
    SUPPORT_CENTERS: FlatPatchSamplingCfg(num_patches=NUM_STONES + 2, patch_radius=0.03),
  })

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator,
  ) -> TerrainOutput:
    level = min(int(difficulty * len(self.layouts)), len(self.layouts) - 1)
    layout = self.layouts[level]
    supports = course_supports(layout, rng=rng)
    sx, sy = layout.tile_size
    body = spec.body("terrain")
    friction = (1.0, 0.0, 0.0)
    if self.backend == "heightfield":
      height = course_heightfield(layout, self.horizontal_scale, supports=supports)
      depth = layout.support_top_z - layout.void_floor_z
      field = spec.add_hfield(
        name=f"stones_heightfield_{len(spec.hfields)}",
        size=(sx / 2, sy / 2, depth, 0.10), nrow=height.shape[0], ncol=height.shape[1],
        userdata=((height - layout.void_floor_z) / depth).ravel().tolist(),
      )
      geom = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name,
        pos=(sx / 2, sy / 2, layout.void_floor_z), friction=friction,
      )
      geometries = [TerrainGeometry(geom, field)]
    else:
      floor = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX, size=(sx / 2, sy / 2, 0.05),
        pos=(sx / 2, sy / 2, layout.void_floor_z - 0.05),
        friction=friction, rgba=(0.19, 0.21, 0.24, 1.0),
      )
      geometries = [TerrainGeometry(floor)]
      for support in supports:
        x, y = support.center
        length, width = support.size
        half_height = (support.top_z - layout.void_floor_z) / 2
        color = (0.30, 0.59, 0.62, 1.0) if support.id in (0, NUM_STONES + 1) else (
          (0.77, 0.52, 0.26, 1.0) if y > 0 else (0.36, 0.54, 0.75, 1.0)
        )
        geom = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX, size=(length / 2, width / 2, half_height),
          pos=(TILE_PADDING + x, sy / 2 + y, support.top_z - half_height),
          friction=friction, rgba=color,
        )
        geometries.append(TerrainGeometry(geom))
    shift = np.array((TILE_PADDING, sy / 2, 0.0))
    centers = np.array([(*support.center, support.top_z) for support in supports])
    return TerrainOutput(
      np.asarray(layout.spawn) + shift, geometries,
      flat_patches={SUPPORT_CENTERS: centers + shift},
    )


def parkour_stones_terrain_cfg(
  *, curriculum: bool = True, target: StonesLayout = original_target,
  columns: int = 1, backend: Literal["box", "heightfield"] = "box",
) -> TerrainGeneratorCfg:
  layouts = (*training_curriculum[:-1], target) if curriculum and target == original_target else (target,)
  if curriculum and target != original_target:
    raise ValueError("Use fixed mode for custom target layouts.")
  for layout in layouts:
    course_supports(layout)
  if columns < 1:
    raise ValueError("At least one terrain column is required.")
  return TerrainGeneratorCfg(
    size=target.tile_size, curriculum=curriculum, num_rows=len(layouts), num_cols=columns,
    color_scheme="height",
    sub_terrains={
      f"stones_{column}": StonesTerrainCfg(layouts=layouts, backend=backend)
      for column in range(columns)
    },
  )
