"""Robot-independent terrain presets shared across tasks."""

from copy import deepcopy

from mjlab.terrains.config import ROUGH_TERRAINS_CFG
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg


def stairs_terrain_cfg() -> TerrainGeneratorCfg:
  """Mix 70/20/10 terrains with ten difficulty bands over 1–20 cm steps."""
  cfg = deepcopy(ROUGH_TERRAINS_CFG)
  cfg.num_rows = 10
  cfg.difficulty_range = (0.0, 1.0)
  proportions = {"pyramid_stairs": 0.7, "pyramid_stairs_inv": 0.2, "flat": 0.1}
  cfg.sub_terrains = {name: cfg.sub_terrains[name] for name in proportions}
  for name, proportion in proportions.items():
    cfg.sub_terrains[name].proportion = proportion
  for name in ("pyramid_stairs", "pyramid_stairs_inv"):
    cfg.sub_terrains[name].step_height_range = (0.01, 0.2)
  return cfg
