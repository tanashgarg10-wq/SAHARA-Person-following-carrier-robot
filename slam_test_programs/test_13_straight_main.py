"""Measure trajectory error at every step on forward and reverse drives."""
import unittest
import numpy as np
from sahara_slam import Slam, cloud
from sim_room import room_packet


class StraightMainTests(unittest.TestCase):
    def drive(self, distance):
        slam = Slam()
        errors = []
        for frame, x in enumerate(np.linspace(0, distance, 25)):
            self.assertTrue(slam.add(cloud(room_packet(x))), f"rejected frame {frame}")
            errors.append(slam.pose - [x, 0, 0])
        error = np.array(errors)
        rms = np.sqrt(np.mean(np.sum(error[:, :2] ** 2, axis=1)))
        self.assertLess(rms, 0.045)
        self.assertLess(np.max(abs(error[:, 1])), 0.04)
        self.assertLess(np.max(abs(error[:, 2])), 0.05)
        self.assertGreaterEqual(len(slam.poses), 4)
        self.assertEqual(slam.loops, 0)
        np.testing.assert_allclose(slam.pose, [distance, 0, 0], atol=0.06)
        print(f"distance={distance:+.2f} m, RMS={rms:.4f} m, keyframes={len(slam.poses)}")

    def test_forward_drive(self):
        self.drive(0.80)

    def test_reverse_drive(self):
        self.drive(-0.65)


if __name__ == "__main__":
    unittest.main(verbosity=2)
