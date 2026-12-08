"""Verify bin collisions and circular wrap at the scanner seam."""
import unittest
import itertools
import math
from scan_bridge import PACKET, pack_scan
from sim_room import point


class DuplicateAnglesTests(unittest.TestCase):
    def test_order_cannot_change_the_nearest_return(self):
        points = [point(0, 2), point(2 * math.pi, 1), point(0, 3)]
        for order in itertools.permutations(points):
            with self.subTest(ranges=[p.range for p in order]):
                bins = PACKET.unpack(pack_scan(order))
                self.assertEqual(bins[0], 1000)
                self.assertEqual(sum(value != 0 for value in bins), 1)

    def test_wrap_near_zero(self):
        points = [point(math.radians(d), r) for d, r in
                  [(-0.2, 1.5), (359.8, 2.2), (360.3, 0.8)]]
        bins = PACKET.unpack(pack_scan(points))
        self.assertEqual(bins[0], 800)
        self.assertEqual(sum(bins), 800)

    def test_neighbouring_bins_stay_separate(self):
        points = [point(math.radians(d), r) for d, r in [(-1, 1), (0, 2), (1, 3)]]
        bins = PACKET.unpack(pack_scan(points))
        self.assertEqual((bins[359], bins[0], bins[1]), (3000, 2000, 1000))


if __name__ == "__main__":
    unittest.main(verbosity=2)
