"""Bound pose drift and keyframe growth during a stationary dwell."""
import unittest
import numpy as np
from scan_bridge import PACKET
from sahara_slam import Slam, cloud
from sim_room import room_packet


class StationaryTests(unittest.TestCase):
    def check_dwell(self, jitter_mm):
        slam = Slam()
        rng = np.random.default_rng(10)
        ranges = np.array(PACKET.unpack(room_packet()))
        worst_drift = 0
        for sample in range(25):
            jitter = rng.integers(-jitter_mm, jitter_mm + 1, len(ranges))
            reading = np.where(ranges > 0, ranges + jitter, 0)
            self.assertTrue(slam.add(cloud(PACKET.pack(*reading))), f"scan {sample}")
            worst_drift = max(worst_drift, np.linalg.norm(slam.pose[:2]))
        self.assertEqual(len(slam.poses), 1)
        self.assertEqual(len(slam.edges), 0)
        self.assertEqual(slam.loops, 0)
        return worst_drift

    def test_repeated_identical_scans(self):
        self.assertLess(self.check_dwell(0), 1e-6)

    def test_small_stationary_range_jitter(self):
        self.assertLess(self.check_dwell(3), 0.01)


if __name__ == "__main__":
    unittest.main(verbosity=2)
