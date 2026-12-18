"""Check the generated camera code against exhaustive triangle queries without JAX."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import axis_tiles, folds, near_plane, perspective, slopes, relative, tie_probe
from ray_sweep import Case
from test_perspective import SLOPES, triangle_oracle


def build_checks(root):
    source = Path(__file__).with_name("ray_sweep.py").read_text()
    (root / "regular.py").write_text(source.replace(tie_probe.PIN, relative.PIN))
    for patch in (folds, perspective, near_plane, axis_tiles):
        patch.build(root)
    for name in ("view", "near"):
        text = slopes.transform((root / (name + ".py")).read_text(), name == "near")
        compile(text, name, "exec")
        scope = {"np": np}
        exec(text[text.index("def profile") : text.index("def tone")], scope)
        yield scope


class SlopeTests(unittest.TestCase):
    def test_metrics(self):
        c = Case("tiny", 29, 17, 31, 1)
        with TemporaryDirectory() as d:
            for code in build_checks(Path(d)):
                for slope in SLOPES:
                    result, _ = triangle_oracle(c, slope)
                    result[..., 9:12] /= -result[..., 11:12]
                    self.assertTrue(code["check_bvh"](c, slope, result)["ok"])
                    mask = np.ones(result.shape[:2], bool)
                    self.assertEqual(
                        code["diagnose"](c, slope, result, mask)["still_wrong"], 0
                    )
                    bad = result.copy()
                    bad[..., 0] /= np.linalg.norm(result[..., 9:12], axis=-1)
                    self.assertFalse(code["check_bvh"](c, slope, bad)["ok"])
                    result[..., 9:12] *= 2
                    with self.assertRaisesRegex(ValueError, "dz"):
                        code["check_bvh"](c, slope, result)

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            slopes.transform("", False)


class FocusTests(unittest.TestCase):
    def test_fixed_plane(self):
        from focus import focused
        from perspective import axes

        c = Case("8k", 7680, 4320, 4096, 1)
        for slope in SLOPES:
            for o, d in zip(axes(c, (0.0, 0.0)), axes(c, slope)):
                origin = 3 * o
                corrected = focused(origin, d, 0.5)
                anchor = origin + 0.5 * d
                np.testing.assert_allclose(
                    origin.astype(np.float32).astype(float) + 0.5 * corrected,
                    anchor,
                    atol=1e-15,
                    rtol=0,
                )
                raw = origin.astype(np.float32).astype(float) + 0.5 * d.astype(
                    np.float32
                )
                new = origin.astype(np.float32).astype(float) + 0.5 * corrected.astype(
                    np.float32
                )
                self.assertTrue(np.all(abs(new - anchor) <= abs(raw - anchor) + 1e-15))
        with self.assertRaises(ValueError):
            focused(1.0, 1.0, 0.0)

    def test_boundary(self):
        from focus import focused
        from perspective import axes, profile

        c = Case("8k", 7680, 4320, 4096, 1)
        x, z, _ = profile(c.grid)
        x, z = x.astype(float), z.astype(float)
        dx = axes(c, (0.639, -0.417))[0][1413]
        origin = 3 * axes(c, (0.0, 0.0))[0][1413]

        def strip(o, r):
            u = (o - x[:-1] + r * (1 - z[:-1])) / (np.diff(x) + r * np.diff(z))
            return np.flatnonzero((u >= 0) & (u < 1)).tolist()

        self.assertEqual(strip(origin, dx), [478])
        o = float(np.float32(origin))
        self.assertEqual(strip(o, float(np.float32(dx))), [479])
        self.assertEqual(strip(o, float(np.float32(focused(origin, dx, 0.5)))), [478])
