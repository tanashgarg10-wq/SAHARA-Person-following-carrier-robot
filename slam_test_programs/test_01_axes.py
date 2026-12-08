"""Verify the YDLidar-to-map coordinate convention before testing motion."""
import unittest
import math
import numpy as np
from scan_bridge import pack_scan
from sahara_slam import cloud
from sim_room import point


class AxesTests(unittest.TestCase):
    def test_cardinal_landmarks(self):
        for degrees, expected in [(0, [1, 0]), (90, [0, -1]),
                                  (-90, [0, 1]), (180, [-1, 0])]:
            with self.subTest(sensor_degrees=degrees):
                packet = pack_scan([point(math.radians(degrees), 1)])
                np.testing.assert_allclose(cloud(packet)[0], expected, atol=1e-8)

    def test_asymmetric_scene_preserves_handedness(self):
        # Different distances make a front/right swap visible.
        points = [point(0, 1), point(math.pi / 2, 2), point(-math.pi / 2, 3)]
        observed = cloud(pack_scan(points))
        np.testing.assert_allclose(observed, [[1, 0], [0, 3], [0, -2]], atol=1e-8)

    def test_slanted_ray_preserves_range(self):
        for degrees in range(-175, 180, 14):
            with self.subTest(degrees=degrees):
                p = cloud(pack_scan([point(math.radians(degrees), 1.75)]))[0]
                self.assertAlmostEqual(np.linalg.norm(p), 1.75)
                self.assertAlmostEqual(math.atan2(p[1], p[0]), -math.radians(degrees))


if __name__ == "__main__":
    unittest.main(verbosity=2)
