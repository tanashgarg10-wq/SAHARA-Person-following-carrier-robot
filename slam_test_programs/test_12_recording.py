"""Check fixed-size scan framing, EOF and damaged final records."""
import unittest
import io
from scan_bridge import PACKET
from sahara_slam import packets
from sim_room import room_packet


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.scans = [room_packet(x / 100) for x in range(5)]

    def test_complete_stream_preserves_order_and_bytes(self):
        raw = b"".join(self.scans)
        self.assertEqual(len(raw), 5 * PACKET.size)
        self.assertEqual(list(packets(io.BytesIO(raw))), self.scans)

    def test_empty_stream_finishes_cleanly(self):
        self.assertEqual(list(packets(io.BytesIO())), [])

    def test_intact_prefix_and_truncated_last_record(self):
        for missing in (1, 17, PACKET.size - 1):
            with self.subTest(missing=missing):
                stream = io.BytesIO(b"".join(self.scans)[:-missing])
                reader = packets(stream)
                for expected in self.scans[:-1]:
                    self.assertEqual(next(reader), expected)
                with self.assertRaisesRegex(ValueError, "Incomplete final scan"):
                    next(reader)


if __name__ == "__main__":
    unittest.main(verbosity=2)
