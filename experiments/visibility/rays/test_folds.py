"""Small independent mesh comparison, including visibility behind ridges."""

import unittest

import numpy as np
from folds import check_bvh, geometry, reference
from ray_sweep import Case


class TestFoldedReference(unittest.TestCase):
    def test_triangle_oracle(self):
        c = Case("tiny", 29, 17, 31, 1)
        vertices, faces, albedo = geometry(c)
        a, b, d = vertices[faces].astype(float).transpose(1, 0, 2)
        e1, e2 = b - a, d - a
        for sx in (0.0, 0.7, 9.0):
            slope = (sx, 0.0)
            depth, color, hit, shadow, _ = reference(c, slope)
            ray = np.array([sx, 0.0, -1.0]) / np.hypot(1, sx)
            h = np.cross(ray, e2)
            det = (e1 * h).sum(1)
            result = np.zeros((c.height, c.width, 9))
            for iy, ix in np.ndindex(depth.shape):
                origin = np.array(
                    [
                        ((ix + 0.5) / c.width - 0.5) * 4.2 + 0.0137 - 3 * sx,
                        ((iy + 0.5) / c.height - 0.5) * 3.6 - 0.0093,
                        4.0,
                    ]
                )
                diff = origin - a
                u = (diff * h).sum(1) / det
                q = np.cross(diff, e1)
                v = (ray * q).sum(1) / det
                t = (e2 * q).sum(1) / det
                valid = (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0)
                index = np.where(valid, t, 128.0).argmin()
                self.assertEqual(hit[iy, ix], valid.any())
                result[iy, ix, 0] = 128
                if valid.any():
                    self.assertAlmostEqual(t[index], depth[iy, ix], places=9)
                    np.testing.assert_allclose(color[iy, ix], albedo[index])
                    self.assertEqual(shadow[iy, ix], t[index] < 3.22 * np.hypot(1, sx))
                    result[iy, ix, 0] = t[index]
                    result[iy, ix, 4:7] = albedo[index]
                    result[iy, ix, 7:9] = [1, shadow[iy, ix]]
            self.assertTrue(check_bvh(c, slope, result)["ok"])
            result[:, :, 8] = 1
            self.assertFalse(check_bvh(c, slope, result)["ok"])
            result[:] = 0
            self.assertFalse(check_bvh(c, slope, result)["ok"])


if __name__ == "__main__":
    unittest.main()
