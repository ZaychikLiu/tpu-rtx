"""Offline tamper tests. Run from robot with the Meta-World environment."""

import unittest
from types import SimpleNamespace
import numpy as np
from shutter import visibility, update
from shutter_score import check_frame


class ShutterTests(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(marker=35, panels=[12, 14])
        self.ref = np.zeros((3, 8, 8), int)
        self.ref[:, 1:4, 1:4] = 35
        self.masked = self.ref.copy()
        self.masked[0] = 12
        self.masked[1] = 14

    def test_real_cover(self):
        v = visibility(self.model, self.ref, self.masked, 3)
        f = [16, "hidden", None, v, "aa" * 32]
        self.assertEqual(check_frame(f, 16, 3, 128), 2)
        self.assertEqual(
            check_frame([16, "hidden", None, [[0, 0, 0]] * 3, "aa" * 32], 16, 3, 128), 0
        )

    def test_fake_pair(self):
        v = visibility(self.model, self.ref, self.masked, 3)
        with self.assertRaises(ValueError):
            check_frame([16, "02", [0, 0.8, 0.15], v, "aa" * 32], 16, 3, 128)

    def test_black_is_not_occlusion(self):
        with self.assertRaises(ValueError):
            visibility(self.model, self.ref, np.zeros_like(self.ref), 3)

    def test_leak(self):
        self.masked[0, 1, 2] = 35
        with self.assertRaises(ValueError):
            visibility(self.model, self.ref, self.masked, 3)

    def test_rule(self):
        old = (8, [0, 0.8, 0.15])
        self.assertEqual(update(old, None, 12, "cache"), old)
        self.assertEqual(update(old, None, 12, "clear"), (None, None))
        self.assertEqual(update(old, [0, 0.9, 0.1], 32, "clear"), (32, [0, 0.9, 0.1]))


if __name__ == "__main__":
    unittest.main()
