"""Check loop constraints, pose corrections and final return on a square."""
import unittest
import numpy as np
from sahara_slam import Slam, cloud
from sim_room import room_packet, square


class LoopMainTests(unittest.TestCase):
    def test_return_to_start_with_fixed_sensor_heading(self):
        slam = Slam()
        max_error = 0.0
        for frame, truth in enumerate(square()):
            self.assertTrue(slam.add(cloud(room_packet(*truth))), f"rejected {frame}")
            error = np.linalg.norm(slam.pose[:2] - truth[:2])
            max_error = max(max_error, error)

        revisits = [(i, j) for i, j, delta in slam.edges if j - i > 1]
        self.assertGreater(slam.loops, 0)
        self.assertEqual(len(revisits), slam.loops)
        self.assertTrue(all(j - i >= 10 for i, j in revisits))
        self.assertEqual(len(slam.edges), len(slam.poses) - 1 + slam.loops)
        np.testing.assert_array_equal(slam.poses[0], np.zeros(3))
        self.assertLess(np.linalg.norm(slam.pose[:2]), 0.10)
        self.assertLess(abs(slam.pose[2]), 0.06)
        self.assertLess(max_error, 0.12)
        print(f"closures={revisits}, largest position error={max_error:.4f} m")

    def test_short_open_path_has_no_loop_edges(self):
        slam = Slam()
        for x in np.linspace(0, 0.45, 12):
            self.assertTrue(slam.add(cloud(room_packet(x))))
        self.assertEqual(slam.loops, 0)
        self.assertEqual(len(slam.edges), len(slam.poses) - 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
