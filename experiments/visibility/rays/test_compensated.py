"""Predict vulnerable columns independently of the measured device errors."""

import unittest
import numpy as np
from compensated import residual
from focus import focused
from perspective import axes, profile
from ray_sweep import Case


def collapsed_edges():
    c = Case("8k", 7680, 4320, 4096, 1)
    slope = (-1.751, 0.094)
    x, z, _ = profile(c.grid)
    dx, dy = axes(c, slope)
    ox, oy = -3 * slope[0], -3 * slope[1]
    dx, dy = [focused(o, d, 3.5).astype(np.float32) for o, d in ((ox, dx), (oy, dy))]
    q = np.float32(ox)
    xx, zz = x.astype(float), z.astype(float)
    for start in range(0, c.width, 64):
        d = dx[start : start + 64, None]
        a = float(q) - xx + (4 - zz) * d.astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            u = a[:, :-1] / (np.diff(xx) + d.astype(float) * np.diff(zz))
            t = np.where((u >= 0) & (u < 1), 4 - zz[:-1] - u * np.diff(zz), np.inf)
        i = np.where(np.isfinite(t.min(1)))[0]
        k = t.argmin(1)[i]
        for v in (k, k + 1):
            raw = (q - x[v]) + (np.float32(4) - z[v]) * d[i, 0]
            new = residual(q, np.float32(4), d[i, 0], x[v], z[v], np)
            for h in np.flatnonzero((raw == 0) & (a[i, v] != 0)):
                row = i[h]
                valid = (
                    np.abs(float(np.float32(oy)) + dy.astype(float) * t[row, k[h]])
                    <= 1.5
                )
                yield (
                    start + int(row),
                    int(v[h]),
                    int(valid.sum()),
                    float(a[row, v[h]]),
                    float(new[h]),
                )


class Compensation(unittest.TestCase):
    def test_low_camera(self):
        records = list(collapsed_edges())
        self.assertEqual(
            [r[:3] for r in records], [(3076, 254, 3088), (3354, 847, 3222)]
        )
        for *_, exact, computed in records:
            self.assertGreater(exact, 0)
            self.assertEqual(exact, computed)

    def test_random_near_edges(self):
        rng = np.random.default_rng(92702)
        for distance in (np.float32(1), np.float32(4)):
            o, d, z = (
                rng.uniform([-18, -7, 0.1], [18, 7, 0.9], (65536, 3)).astype("f").T
            )
            x = (o.astype(float) + (float(distance) - z.astype(float)) * d).astype("f")
            exact = o.astype(float) - x + (float(distance) - z.astype(float)) * d
            classic = (o - x) + (distance - z) * d
            intercept = (o + distance * d - x) - z * d
            comp = residual(o, distance, d, x, z, np)
            self.assertEqual(comp.dtype, np.float32)
            errors = [
                int(np.count_nonzero(np.sign(y) != np.sign(exact)))
                for y in (classic, intercept)
            ]
            self.assertEqual(
                errors, [17834, 26511] if distance == 1 else [40313, 23454]
            )
            np.testing.assert_array_equal(np.sign(comp), np.sign(exact))
