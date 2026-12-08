"""Cross-check rigid transforms against hand-computed and seeded poses."""
import unittest
import numpy as np
from sahara_slam import compose, relative, transform, wrap


class PoseMathTests(unittest.TestCase):
    def test_forward_after_quarter_turn(self):
        start = np.array([1.0, 2.0, np.pi / 2])
        delta = np.array([0.5, 0, 0])
        np.testing.assert_allclose(compose(start, delta), [1, 2.5, np.pi / 2])

    def test_crossing_pi(self):
        a = np.array([1, 2, 3.0])
        b = np.array([-0.2, 0.4, 0.7])
        pose = compose(a, b)
        self.assertLess(pose[2], 0)
        np.testing.assert_allclose(relative(a, pose), b, atol=1e-9)

    def test_pose_chain_matches_transforming_points_twice(self):
        rng = np.random.default_rng(4)
        landmarks = rng.normal(size=(32, 2))
        for trial in range(25):
            a, b = rng.normal(size=(2, 3))
            with self.subTest(trial=trial):
                combined = transform(landmarks, compose(a, b))
                sequential = transform(transform(landmarks, b), a)
                np.testing.assert_allclose(combined, sequential, atol=1e-10)
                self.assertAlmostEqual(wrap(compose(a, b)[2] - a[2] - b[2]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
