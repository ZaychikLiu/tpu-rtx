"""Independent FP64 Möller–Trumbore checks for the folded perspective scene."""

import unittest

import numpy as np

from folds import geometry
from ray_sweep import Case

SLOPES = ((0.13, -0.08), (-0.86, 0.29), (3.25, -0.68))


def triangle_oracle(c, slope):
    sx, sy = slope
    vertices, faces, albedo = geometry(c)
    a, b, d = vertices[faces].astype(np.float64).transpose(1, 0, 2)
    e1, e2 = b - a, d - a
    origin = np.array([-3 * sx, -3 * sy, 4.0])
    diff = origin - a
    q = np.cross(diff, e1)
    numerator = np.einsum("ij,ij->i", e2, q)
    result = np.zeros((c.height, c.width, 12), dtype=np.float64)
    result[..., 0] = 128.0
    layers = np.zeros(result.shape[:2], dtype=int)
    for i, j in np.ndindex(layers.shape):
        ray = np.array([
            sx + (((j + 0.5) / c.width - 0.5) * 4.2 + 0.0137) / 3,
            sy + (((i + 0.5) / c.height - 0.5) * 3.6 - 0.0093) / 3,
            -1.0,
        ])
        scale = np.linalg.norm(ray)
        ray /= scale
        pixel = result[i, j]
        pixel[9:12] = ray
        h = np.cross(ray, e2)
        det = np.einsum("ij,ij->i", e1, h)
        inv = np.divide(1.0, det, out=np.zeros_like(det), where=det != 0)
        u = np.einsum("ij,ij->i", diff, h) * inv
        v = np.einsum("ij,j->i", q, ray) * inv
        t = numerator * inv
        valid = (det != 0) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0)
        layers[i, j] = valid.sum()
        if valid.any():
            winner = np.where(valid, t, np.inf).argmin()
            pixel[0] = t[winner]
            pixel[3] = 1.0  # Sweep input supplies +Z at every vertex.
            pixel[4:7] = albedo[winner]
            pixel[7:9] = (1, t[winner] < 3.22 * scale)
    return result, layers


class TestPerspective(unittest.TestCase):
    def test_triangle_oracle(self):
        from perspective import check_bvh, reference

        c = Case("tiny", 29, 17, 31, 1)
        for slope in SLOPES:
            with self.subTest(slope=slope):
                result, layers = triangle_oracle(c, slope)
                depth, rgb, hit, shadow, count = reference(c, slope)
                np.testing.assert_allclose(depth, result[..., 0], atol=1e-9, rtol=0)
                np.testing.assert_allclose(rgb, result[..., 4:7], atol=1e-7, rtol=0)
                np.testing.assert_array_equal(hit, result[..., 7])
                np.testing.assert_array_equal(shadow, result[..., 8])
                np.testing.assert_array_equal(count, layers)
                report = check_bvh(c, slope, result)
                self.assertTrue(report["ok"], report)
                for column, value in ((7, 1), (8, 1), (slice(4, 7), 0)):
                    with self.subTest(column=column):
                        bad = result.copy()
                        bad[..., column] = value
                        self.assertFalse(check_bvh(c, slope, bad)["ok"])


if __name__ == "__main__":
    unittest.main()
