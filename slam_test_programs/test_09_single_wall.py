"""Measure geometric ambiguity with rotated walls and a corner control."""
import unittest
import numpy as np
from sahara_slam import Slam, match, rotation


class SingleWallTests(unittest.TestCase):
    def make_wall(self, angle):
        wall = np.column_stack((np.linspace(-2, 2, 100), np.ones(100)))
        return wall @ rotation(angle).T

    def test_wall_orientation_does_not_resolve_ambiguity(self):
        for angle in (0, 0.25, np.pi / 2, 2.2):
            wall = self.make_wall(angle)
            with self.subTest(angle=angle):
                self.assertFalse(Slam().add(wall))
                self.assertIsNone(match(wall, wall, np.zeros(3)))

    def test_tiny_depth_noise_does_not_create_a_corner(self):
        rng = np.random.default_rng(9)
        wall = self.make_wall(0)
        wall[:, 1] += rng.normal(0, 0.003, len(wall))
        self.assertFalse(Slam().add(wall))

    def test_second_wall_provides_an_independent_direction(self):
        corner = np.vstack((self.make_wall(0), self.make_wall(np.pi / 2)))
        self.assertTrue(Slam().add(corner))
        pose = match(corner, corner, np.zeros(3))
        np.testing.assert_allclose(pose, np.zeros(3), atol=1e-8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
