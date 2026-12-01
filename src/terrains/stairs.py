"""Stair terrain-generator preset shared across tasks."""

import math
from copy import deepcopy
from dataclasses import fields

import mujoco
import numpy as np
from mjlab.terrains import BoxPyramidStairsTerrainCfg
from mjlab.terrains.config import ROUGH_TERRAINS_CFG
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg, TerrainOutput


class _UphillStairsTerrainCfg(BoxPyramidStairsTerrainCfg):
  """Use the stock staircase with the spawn origin on the lower apron."""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    output = super().function(difficulty, spec, rng)
    # Start within the flat apron, facing the first riser along +X.
    output.origin[0] = 0.1 * self.border_width
    output.origin[2] = 0.0
    return output


def stairs_terrain_cfg() -> TerrainGeneratorCfg:
  """Mix RP_wd-style stair terrains with twenty difficulty bands."""
  cfg = deepcopy(ROUGH_TERRAINS_CFG)
  cfg.num_rows = 20
  cfg.difficulty_range = (0.0, 1.0)
  proportions = {"pyramid_stairs": 0.15, "pyramid_stairs_inv": 0.65, "flat": 0.2}
  cfg.sub_terrains = {name: cfg.sub_terrains[name] for name in proportions}
  for name, proportion in proportions.items():
    cfg.sub_terrains[name].proportion = proportion
  for name in ("pyramid_stairs", "pyramid_stairs_inv"):
    cfg.sub_terrains[name].step_height_range = (0.01, 0.2)
    cfg.sub_terrains[name].platform_width = 1.5
  return cfg


def fixed_height_stairs_terrain_cfg(height: float, seed: int) -> TerrainGeneratorCfg:
  """Build one uphill playback tile with the training staircase dimensions."""
  if not math.isfinite(height) or height <= 0.0:
    raise ValueError("--stair-height must be a finite positive height in metres.")

  cfg = stairs_terrain_cfg()
  stairs = cfg.sub_terrains["pyramid_stairs"]
  params = {field.name: getattr(stairs, field.name) for field in fields(stairs)}
  params.update(proportion=1.0, step_height_range=(height, height))
  cfg.sub_terrains = {"pyramid_stairs": _UphillStairsTerrainCfg(**params)}
  cfg.num_rows = cfg.num_cols = 1
  cfg.curriculum = False
  cfg.seed = seed
  return cfg
