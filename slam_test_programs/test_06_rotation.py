"""Check rotation sign, reversibility and heading across the pi boundary."""
import unittest
import numpy as np
from sahara_slam import cloud, match, wrap
from sim_room import room_packet


class RotationTests(unittest.TestCase):
    def check_pair(self, initial, final):
        first = cloud(room_packet(yaw=initial))
        second = cloud(room_packet(yaw=final))
        observed = match(first, second, np.zeros(3))
        self.assertIsNotNone(observed)
        self.assertLess(np.linalg.norm(observed[:2]), 0.025)
        target = wrap(final - initial)
        self.assertLess(abs(wrap(observed[2] - target)), 0.025)
        return observed[2]

    def test_both_turn_directions(self):
        for angle in [-0.08, -0.04, 0.04, 0.08]:
            with self.subTest(angle=angle):
                measured = self.check_pair(0, angle)
                self.assertEqual(np.sign(measured), np.sign(angle))

    def test_wrapped_heading(self):
        a = np.deg2rad(178)
        b = np.deg2rad(-178)
        forward = self.check_pair(a, b)
        reverse = self.check_pair(b, a)
        self.assertLess(abs(forward + reverse), 0.025)


if __name__ == "__main__":
    unittest.main(verbosity=2)
