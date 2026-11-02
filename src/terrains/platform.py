"""Two-level platform geometry and terrain-generator preset."""

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains import BoxFlatTerrainCfg, SubTerrainCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg, TerrainGeometry, TerrainOutput
from mjlab.terrains.utils import make_border


@dataclass(kw_only=True)
class BoxDoublePitTerrainCfg(SubTerrainCfg):
  """Two concentric platform levels surrounding a square center area."""

  pit_depth_range: tuple[float, float] = (0.1, 0.8)
  platform_width: float = 1.5

  def function(self, difficulty, spec, rng):
    del rng
    depth = self.pit_depth_range[0] + difficulty * (
      self.pit_depth_range[1] - self.pit_depth_range[0]
    )
    total_depth = 2 * depth
    inner_size = tuple(
      self.platform_width + (size - self.platform_width) * 0.6
      for size in self.size
    )
    center = (self.size[0] / 2, self.size[1] / 2)
    terrain_body = spec.body("terrain")

    boxes = make_border(
      terrain_body,
      self.size,
      inner_size,
      total_depth,
      (*center, -total_depth / 2),
    )
    boxes += make_border(
      terrain_body,
      inner_size,
      (self.platform_width, self.platform_width),
      total_depth,
      (*center, -total_depth),
    )
    boxes.append(
      terrain_body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(self.size[0] / 2, self.size[1] / 2, 0.5),
        pos=(*center, -total_depth - 0.5),
      )
    )

    return TerrainOutput(
      origin=np.array([*center, -total_depth]),
      geometries=[TerrainGeometry(geom=box) for box in boxes],
    )


def platform_terrain_cfg() -> TerrainGeneratorCfg:
  """Create a 70/30 mix of two-level platforms and flat terrain."""
  return TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=30.0,
    num_rows=20,
    curriculum=True,
    sub_terrains={
      "platform": BoxDoublePitTerrainCfg(proportion=0.7),
      "flat": BoxFlatTerrainCfg(proportion=0.3),
    },
  )
