"""Verify known cells, grid orientation, bounds and resolution changes."""
import unittest
import numpy as np
from sahara_slam import Slam, cloud
from sim_room import room_packet


class MappingTests(unittest.TestCase):
    def test_empty_mapper_has_no_map(self):
        with self.assertRaisesRegex(ValueError, "No accepted scans"):
            Slam().grid()

    def test_known_world_points_at_two_resolutions(self):
        slam = Slam()
        self.assertTrue(slam.add(cloud(room_packet())))
        for res in (0.05, 0.10):
            image, origin = slam.grid(res)
            def pixel(x, y):
                u, v = np.floor((np.array([x, y]) - origin) / res).astype(int)
                return image[v, u]
            with self.subTest(resolution=res):
                self.assertEqual(pixel(0, 0), 254)
                self.assertEqual(pixel(0.50, 0), 254)
                self.assertEqual(pixel(2.7, 0), 0)
                self.assertEqual(image[0, 0], 205)
                self.assertEqual(set(np.unique(image)), {0, 205, 254})

    def test_rebuilding_a_map_is_repeatable(self):
        slam = Slam()
        self.assertTrue(slam.add(cloud(room_packet())))
        a, origin_a = slam.grid()
        b, origin_b = slam.grid()
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(origin_a, origin_b)


if __name__ == "__main__":
    unittest.main(verbosity=2)
