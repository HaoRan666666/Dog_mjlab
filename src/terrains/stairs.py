"""Stair terrain-generator preset shared across tasks."""

from copy import deepcopy

from mjlab.terrains.config import ROUGH_TERRAINS_CFG
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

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
