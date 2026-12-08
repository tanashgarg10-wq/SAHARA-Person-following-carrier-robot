"""Separate plausible matches from distant, sparse and asymmetric overlaps."""
import unittest
import numpy as np
from sahara_slam import match, cloud
from sim_room import room_packet


class PoorOverlapTests(unittest.TestCase):
    def setUp(self):
        self.room = cloud(room_packet())
        self.seed = np.zeros(3)

    def test_distant_clouds_rejected_in_both_orders(self):
        for offset in ([20, 0], [0, -15], [9, 9]):
            shifted = self.room + offset
            with self.subTest(offset=offset):
                self.assertIsNone(match(self.room, shifted, self.seed))
                self.assertIsNone(match(shifted, self.room, self.seed))

    def test_few_points_cannot_initialize_match(self):
        for count in (0, 1, 10, 34):
            with self.subTest(count=count):
                self.assertIsNone(match(self.room, self.room[:count], self.seed))

    def test_one_small_arc_cannot_explain_the_whole_room(self):
        self.assertIsNone(match(self.room, self.room[:60], self.seed))
        control = match(self.room, self.room.copy(), self.seed)
        np.testing.assert_allclose(control, self.seed, atol=1e-8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
