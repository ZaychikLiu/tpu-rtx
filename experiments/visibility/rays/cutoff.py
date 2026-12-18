"""Count frontmost intersections excluded by the absolute determinant threshold."""

import numpy as np
from boundary import VIEWS
from perspective import axes, profile
from ray_sweep import Case


def cutoff(c, slope):
    x, z, _ = profile(c.grid)
    x, z = x.astype(float), z.astype(float)
    dx, dy = axes(c, slope)
    grid_y = np.linspace(-1.5, 1.5, c.grid + 1).astype(np.float32).astype(float)
    sy = slope[1]
    # Evaluate all x strips and retain full y detail only in susceptible columns.
    output = {}
    for j, rx in enumerate(dx):
        den = np.diff(x) + rx * np.diff(z)
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (-3 * slope[0] - x[:-1] + rx * (4 - z[:-1])) / den
        candidates = np.flatnonzero((u >= 0) & (u < 1))
        if not candidates.size:
            continue
        norm = np.sqrt(1 + rx**2 + dy**2)
        if abs(den[candidates]).min() * np.diff(grid_y).min() / norm.max() > 1e-8:
            continue
        d = 4 - z[candidates] - u[candidates] * np.diff(z)[candidates]
        y = -3 * sy + d[:, None] * dy
        eligible = np.abs(y) <= 1.5
        k = np.where(eligible, d[:, None], np.inf).argmin(0)
        pos = y[k, np.arange(c.height)]
        cell = np.clip(np.searchsorted(grid_y, pos) - 1, 0, c.grid - 1)
        step = np.diff(grid_y)[cell]
        det = np.abs(den[candidates[k]]) * step / norm
        bad = eligible.any(0) & (det <= 1e-8)
        if bad.any():
            output[j] = dict(
                count=int(bad.sum()),
                first=int(np.flatnonzero(bad)[0]),
                low=float(det[bad].min()),
                high=float(det[bad].max()),
            )
    return output


if __name__ == "__main__":
    c = Case("8k", 7680, 4320, 4096, 1)
    for name, slope in VIEWS.items():
        print(name, cutoff(c, slope))
