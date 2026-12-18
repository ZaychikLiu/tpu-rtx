"""Measure the determinant and edge proximity at reference intersections."""

import json, sys
from pathlib import Path
import numpy as np
from perspective import profile, axes
from ray_sweep import Case

VIEWS = {
    "south": (-0.579, -0.352),
    "north": (1.988, 0.436),
    "rim": (-5.147, -0.654),
    "left": (-0.427, 0.182),
    "right": (1.274, -0.356),
    "steep": (-4.183, 0.731),
    "high": (0.639, -0.417),
    "low": (-1.751, 0.094),
    "edge": (5.371, -0.823),
}


def intersection(c, key, ij):
    slope = VIEWS[key]
    x, z, _ = profile(c.grid)
    x, z = x.astype(float), z.astype(float)
    dx, dy = axes(c, slope)
    i, j = ij
    rx, ry = dx[j], dy[i]
    norm = np.sqrt(1 + rx**2 + ry**2)
    den = np.diff(x) + rx * np.diff(z)
    u = (-3 * slope[0] - x[:-1] + rx * (4 - z[:-1])) / den
    d = 4 - z[:-1] - u * np.diff(z)
    y = -3 * slope[1] + ry * d
    valid = (u >= 0) & (u < 1) & (abs(y) <= 1.5)
    if not valid.any():
        return None
    k = np.where(valid, d, np.inf).argmin()
    grid_y = np.linspace(-1.5, 1.5, c.grid + 1).astype(np.float32).astype(float)
    l = np.searchsorted(grid_y, y[k], side="right") - 1
    step = grid_y[l + 1] - grid_y[l]
    v = (y[k] - grid_y[l]) / step
    margin = min(u[k], 1 - u[k], v, 1 - v, abs(u[k] - v))
    return dict(det=float(abs(den[k]) * step / norm), edge=float(margin))


if __name__ == "__main__":
    for file in sys.argv[1:]:
        for r in json.loads(Path(file).read_text()):
            s = r["stages"][0]
            c = Case("check", s["width"], s["height"], s["grid"], 1)
            for k, v in s["conditions"].items():
                o = v["oracle"]
                cases = [intersection(c, k, p) for p in o["examples"]]
                print(
                    r["trial"],
                    k,
                    o["failed_pixels"],
                    [
                        (round(q["det"] * 1e9, 3), round(q["edge"], 7)) if q else None
                        for q in cases
                    ],
                )
