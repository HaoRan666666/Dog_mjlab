"""Single-gap terrain for Go2, with native MJLab terrain rows and variants."""

from dataclasses import dataclass, field

import mujoco
import numpy as np

from mjlab.terrains import SubTerrainCfg
from mjlab.terrains.terrain_generator import (
  FlatPatchSamplingCfg,
  TerrainGeneratorCfg,
  TerrainGeometry,
  TerrainOutput,
)

GAP_DEPTH = 0.36
GAP_WIDTH_BOUNDS = (0.10, 0.50)
GAP_LEVEL_WIDTHS = tuple((lo / 100, (lo + 4) / 100) for lo in range(10, 50, 4))
GAP_EDGES = "gap_edges"
GAP_SPAWN = "gap_spawn"
# MJLab numbers geoms on the terrain body in insertion order.
GAP_BOTTOM_GEOM = "terrain_0"
_BOTTOM_SPEC_NAME = "gap_bottom"
_FLOOR_THICKNESS = 0.20


def _box(body, length, breadth, thickness, x, y, top, color, name=""):
  return body.add_geom(
    name=name,
    type=mujoco.mjtGeom.mjGEOM_BOX,
    pos=(x, y, top - thickness / 2),
    size=(length / 2, breadth / 2, thickness / 2),
    group=0,
    contype=1,
    conaffinity=1,
    rgba=color,
  )


@dataclass(kw_only=True)
class SingleGapTerrainCfg(SubTerrainCfg):
  """Two level platforms with a solid floor 360 mm below the opening."""

  width_range: tuple[float, float] = GAP_WIDTH_BOUNDS
  shared_floor_size: tuple[float, float] | None = None
  flat_patch_sampling: dict[str, FlatPatchSamplingCfg] = field(
    default_factory=lambda: {
      GAP_EDGES: FlatPatchSamplingCfg(num_patches=2),
      GAP_SPAWN: FlatPatchSamplingCfg(num_patches=1),
    }
  )

  def function(self, difficulty, spec, rng):
    del rng
    length, breadth = self.size
    lower, upper = self.width_range
    if not 0.0 < lower <= upper < length or breadth <= 0:
      raise ValueError("Require positive tile dimensions and a gap narrower than the tile.")
    width = lower + np.clip(difficulty, 0.0, 1.0) * (upper - lower)
    platform_length = (length - width) / 2
    near = platform_length
    far = length - platform_length
    center_y = breadth / 2
    body = spec.body("terrain")
    geometries = []
    floor_color = (0.25, 0.28, 0.32, 1.0)
    if self.shared_floor_size is None:
      floor = _box(body, width, breadth, _FLOOR_THICKNESS, length / 2, center_y,
                   -GAP_DEPTH, floor_color, name=_BOTTOM_SPEC_NAME)
      geometries.append(TerrainGeometry(geom=floor, color=floor_color))
    elif spec.geom(_BOTTOM_SPEC_NAME) is None:
      # The floor is already in world coordinates. Returning it in geometries
      # would translate it to the first tile's origin.
      _box(body, *self.shared_floor_size, _FLOOR_THICKNESS, 0.0, 0.0,
           -GAP_DEPTH, floor_color, name=_BOTTOM_SPEC_NAME)

    platform_color = (0.56, 0.55, 0.51, 1.0)
    for x in (near / 2, (far + length) / 2):
      platform = _box(body, platform_length, breadth, GAP_DEPTH, x, center_y,
                      0.0, platform_color)
      geometries.append(TerrainGeometry(geom=platform, color=platform_color))
    return TerrainOutput(
      origin=np.array([length / 2, center_y, 0.0]),
      geometries=geometries,
      flat_patches={
        GAP_EDGES: np.array([[near, center_y, 0.0], [far, center_y, 0.0]]),
        GAP_SPAWN: np.array([[near, center_y, 0.0]]),
      },
    )


def gap_terrain_cfg(
  *, size: tuple[float, float] = (6.0, 5.0), variants: int = 32, seed: int | None = None
) -> TerrainGeneratorCfg:
  """Each level has independently sampled collision-backed width variants."""
  if variants < 1:
    raise ValueError("Require at least one gap variant per level.")
  levels = len(GAP_LEVEL_WIDTHS)
  floor_size = (levels * size[0], variants * size[1])
  return TerrainGeneratorCfg(
    seed=seed,
    size=size,
    num_rows=levels,
    num_cols=variants,
    curriculum=True,
    sub_terrains={
      f"gap_{i}": SingleGapTerrainCfg(shared_floor_size=floor_size)
      for i in range(variants)
    },
  )
