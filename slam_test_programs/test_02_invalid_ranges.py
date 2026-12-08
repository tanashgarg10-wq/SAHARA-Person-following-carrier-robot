"""Probe near/far clipping, non-finite values and millimetre quantization."""
import unittest
import math
import numpy as np
from scan_bridge import PACKET, pack_scan
from sahara_slam import cloud
from sim_room import point


class InvalidRangesTests(unittest.TestCase):
    def test_range_boundaries(self):
        for r, expected in [(0.249, 0), (0.25, 0), (0.251, 251),
                            (4.999, 4999), (5.0, 5000), (5.001, 0)]:
            with self.subTest(range_m=r):
                bins = PACKET.unpack(pack_scan([point(0, r)]))
                self.assertEqual(bins[0], expected)

    def test_bad_values_do_not_hide_good_return(self):
        bad = [0, -1, math.nan, math.inf, -math.inf, 6.0]
        mixed = [point(0, value) for value in bad] + [point(0, 1.235)]
        mixed.extend(point(angle, 1) for angle in (math.nan, math.inf))
        np.testing.assert_allclose(cloud(pack_scan(mixed)), [[1.235, 0]])

    def test_decoder_filters_out_of_contract_packets(self):
        bins = [0] * 360
        bins[:4] = [1, 249, 5001, 65535]
        self.assertEqual(cloud(PACKET.pack(*bins)).shape, (0, 2))
        self.assertEqual(cloud(pack_scan([])).shape, (0, 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
