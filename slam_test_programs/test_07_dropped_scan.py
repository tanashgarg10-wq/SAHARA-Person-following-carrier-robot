"""Exercise startup dropout, a burst during tracking and recovery."""
import unittest
import numpy as np
from scan_bridge import PACKET
from sahara_slam import Slam, cloud
from sim_room import room_packet


class DroppedScanTests(unittest.TestCase):
    def setUp(self):
        self.slam = Slam()
        self.empty = cloud(bytes(PACKET.size))

    def test_empty_startup_does_not_create_an_anchor(self):
        for _ in range(4):
            self.assertFalse(self.slam.add(self.empty))
        self.assertEqual(len(self.slam.poses), 0)
        self.assertTrue(self.slam.add(cloud(room_packet())))
        self.assertEqual(len(self.slam.poses), 1)

    def test_missing_scans_preserve_state_until_next_observation(self):
        for x in np.linspace(0, 0.22, 8):
            self.assertTrue(self.slam.add(cloud(room_packet(x))))
        pose = self.slam.pose.copy()
        counts = (len(self.slam.poses), len(self.slam.edges))
        for _ in range(6):
            self.assertFalse(self.slam.add(self.empty))
            np.testing.assert_array_equal(self.slam.pose, pose)
            self.assertEqual((len(self.slam.poses), len(self.slam.edges)), counts)
        self.assertTrue(self.slam.add(cloud(room_packet(0.26))))
        np.testing.assert_allclose(self.slam.pose, [0.26, 0, 0], atol=0.035)


if __name__ == "__main__":
    unittest.main(verbosity=2)
