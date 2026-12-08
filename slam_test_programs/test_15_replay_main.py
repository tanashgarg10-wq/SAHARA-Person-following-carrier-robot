"""Run the actual CLI and validate its exported map, metadata and path."""
import unittest
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from sahara_slam import Slam, cloud
from sim_room import room_packet


class ReplayMainTests(unittest.TestCase):
    def test_replay_through_command_line(self):
        frames = [room_packet(x) for x in np.linspace(0, 0.5, 15)]
        reference = Slam()
        for frame in frames:
            self.assertTrue(reference.add(cloud(frame)))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            recording, output = root / "test.bin", root / "result"
            recording.write_bytes(b"".join(frames))
            main = Path(__file__).with_name("sahara_slam.py")
            command = [sys.executable, str(main), "--replay", str(recording), "--out", str(output)]
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            self.assertIn("15/15 accepted", result.stdout)

            magic, dims, depth, pixels = (output / "map.pgm").read_bytes().split(b"\n", 3)
            width, height = map(int, dims.split())
            self.assertEqual((magic, depth), (b"P5", b"255"))
            image, origin = reference.grid()
            self.assertEqual((height, width), image.shape)
            self.assertEqual(pixels, image[::-1].tobytes())
            metadata = (output / "map.yaml").read_text()
            self.assertIn("resolution: 0.05", metadata)
            self.assertIn(f"origin: [{origin[0]}, {origin[1]}, 0.0]", metadata)
            trajectory = np.loadtxt(output / "keyframes.csv", delimiter=",", skiprows=1)
            np.testing.assert_allclose(trajectory, reference.poses)
            self.assertGreater(trajectory[-1, 0], 0.30)

            # A second invocation must not overwrite the first recording's outputs.
            again = subprocess.run(command, capture_output=True)
            self.assertNotEqual(again.returncode, 0)
            self.assertEqual((output / "map.pgm").read_bytes().split(b"\n", 3)[-1], pixels)


if __name__ == "__main__":
    unittest.main(verbosity=2)
