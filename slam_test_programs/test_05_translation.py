"""Measure translation error independently on both axes and in reverse."""
import unittest
import numpy as np
from sahara_slam import cloud, match
from sim_room import room_packet


class TranslationTests(unittest.TestCase):
    def estimate(self, first, second):
        pose = match(cloud(room_packet(*first)), cloud(room_packet(*second)), np.zeros(3))
        self.assertIsNotNone(pose, f"ICP rejected {first} -> {second}")
        return pose

    def test_axis_and_diagonal_moves(self):
        for x, y in [(0.08, -0.04), (-0.08, 0), (0, 0.08), (0.05, 0.05)]:
            with self.subTest(dx=x, dy=y):
                pose = self.estimate((0, 0, 0), (x, y, 0))
                self.assertLess(np.linalg.norm(pose[:2] - [x, y]), 0.025)
                self.assertLess(abs(pose[2]), 0.025)

    def test_motion_is_relative_to_reference(self):
        a, b = (0.28, 0.12, 0), (0.36, 0.08, 0)
        forward = self.estimate(a, b)
        backward = self.estimate(b, a)
        np.testing.assert_allclose(forward, [0.08, -0.04, 0], atol=0.025)
        np.testing.assert_allclose(forward + backward, np.zeros(3), atol=0.025)


if __name__ == "__main__":
    unittest.main(verbosity=2)
