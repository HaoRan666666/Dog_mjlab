import unittest

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import TerrainGenerator

from src.terrains.gap import (
  GAP_BOTTOM_GEOM,
  GAP_DEPTH,
  GAP_EDGES,
  GAP_LEVEL_WIDTHS,
  gap_terrain_cfg,
)


class GapTerrainTest(unittest.TestCase):
  def setUp(self):
    self.generator = TerrainGenerator(gap_terrain_cfg(seed=4))
    spec = mujoco.MjSpec()
    self.generator.compile(spec)
    probe = spec.worldbody.add_body(name="probe")
    probe.add_freejoint()
    probe.add_geom(name="foot", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.02, 0, 0])
    self.model = spec.compile()
    self.data = mujoco.MjData(self.model)
    self.floor = self.model.geom(GAP_BOTTOM_GEOM).id
    self.foot = self.model.geom("foot").id

  def ray_from_above(self, x, y):
    hit = np.full(1, -1, dtype=np.int32)
    distance = mujoco.mj_ray(
      self.model, self.data, np.array([x, y, 1.0]), np.array([0.0, 0.0, -1.0]),
      np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8), True,
      self.model.body("probe").id, hit,
    )
    return 1.0 - distance, hit[0]

  def foot_partners(self, x, y, z):
    self.data.qpos[:3] = (x, y, z)
    mujoco.mj_forward(self.model, self.data)
    return {
      partner
      for contact in self.data.contact
      if self.foot in contact.geom and contact.dist < 0
      for partner in contact.geom
      if partner != self.foot
    }

  def test_all_levels_depth_edges_and_collision(self):
    mujoco.mj_forward(self.model, self.data)
    for row, (minimum, maximum) in enumerate(GAP_LEVEL_WIDTHS):
      widths = []
      for edges in self.generator.flat_patches[GAP_EDGES][row]:
        (near, y, _), (far, _, _) = edges
        widths.append(far - near)
        self.assertGreaterEqual(far - near, minimum)
        self.assertLessEqual(far - near, maximum)
        midpoint = (near + far) / 2
        bottom_z, hit = self.ray_from_above(midpoint, y)
        self.assertAlmostEqual(bottom_z, -0.36, places=12)
        self.assertEqual(hit, self.floor)
        for x in (near - 0.001, far + 0.001):
          z, platform = self.ray_from_above(x, y)
          self.assertAlmostEqual(z, 0.0, places=12)
          self.assertNotEqual(platform, self.floor)
          self.assertEqual(self.model.geom_group[platform], 0)
        for x in (near + 0.001, far - 0.001):
          self.assertEqual(self.ray_from_above(x, y)[1], self.floor)
        self.assertEqual(self.foot_partners(midpoint, y, -0.10), set())
        self.assertEqual(self.foot_partners(midpoint, y, -GAP_DEPTH + 0.01), {self.floor})
        near_contact = self.foot_partners(near - 0.08, y, 0.01)
        self.assertTrue(near_contact)
        self.assertNotIn(self.floor, near_contact)
        edge_contact = self.foot_partners(near + 0.01, y, -0.10)
        self.assertTrue(edge_contact)
        self.assertNotIn(self.floor, edge_contact)
      self.assertEqual(len(set(widths)), self.generator.cfg.num_cols)


if __name__ == "__main__":
  unittest.main()
