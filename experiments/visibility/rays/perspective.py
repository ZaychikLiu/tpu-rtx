"""Off-axis pinhole cameras on the extruded folded mesh. All pixels scored."""

import sys
from pathlib import Path
import numpy as np
from folds import profile


def axes(c, slope):
    sx, sy = slope
    dx = sx + (((np.arange(c.width) + 0.5) / c.width - 0.5) * 4.2 + 0.0137) / 3
    dy = sy + (((np.arange(c.height) + 0.5) / c.height - 0.5) * 3.6 - 0.0093) / 3
    return dx, dy


def camera(c, slope):
    dx, dy = axes(c, slope)
    return np.r_[[-3 * slope[0], -3 * slope[1], 4.0], dx, dy].astype(np.float32)


def reference(c, slope):
    x, z, colors = profile(c.grid)
    x, z = x.astype(float), z.astype(float)
    dx, dy = axes(c, slope)
    ox, oy = -3 * slope[0], -3 * slope[1]
    # Each column shares the same intersections with the infinite extrusion.
    # Discard out-of-range y separately per pixel before resolving visibility.
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (ox - x[:-1] + dx[:, None] * (4 - z[:-1])) / (
            np.diff(x) + dx[:, None] * np.diff(z)
        )
    col, strip = np.nonzero((u >= 0) & (u < 1))
    t = 4 - z[strip] - u[col, strip] * np.diff(z)[strip]
    depth = np.full((c.height, c.width), 128.0)
    rgb = np.zeros((*depth.shape, 3), np.float32)
    count = np.zeros_like(depth, dtype=np.int32)
    for j, k, d in zip(col, strip, t):
        valid = abs(oy + dy * d) <= 1.5
        count[:, j] += valid
        nearer = valid & (d < depth[:, j])
        depth[nearer, j] = d
        rgb[nearer, j] = colors[k]
    hit = count > 0
    shadow = depth < 3.22
    scale = np.sqrt(1 + dx[None, :] ** 2 + dy[:, None] ** 2)
    return np.where(hit, depth * scale, 128.0), rgb, hit, shadow, count


def diagnose(c, slope, result, bad):
    # Recompute only disagreements from actual FP32 rays, with FP64 intersections.
    x, z, colors = profile(c.grid)
    x, z = x.astype(float), z.astype(float)
    ox, oy = camera(c, slope)[:2].astype(float)
    rows, cols = np.nonzero(bad)
    n = min(16384, len(rows))
    unresolved = 0
    for start in range(0, n, 256):
        r = result[rows[start : min(n, start + 256)], cols[start : min(n, start + 256)]]
        rx, ry, rz = r[:, 9:12].astype(float).T
        dx = (-rx / rz)[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (ox - x[:-1] + dx * (4 - z[:-1])) / (np.diff(x) + dx * np.diff(z))
            d = 4 - z[:-1] - u * np.diff(z)
            ok = (u >= 0) & (u < 1) & (abs(oy - (ry / rz)[:, None] * d) <= 1.5)
        t = np.where(ok, d, -np.inf).max(1)
        nearest = np.where(ok, d, np.inf).min(1)
        k = np.where(ok, d, np.inf).argmin(1)
        hit = np.isfinite(t)
        rgb = np.where(hit[:, None], colors[k], 0.0)
        dist = np.where(hit, -nearest / rz, 128.0)
        mismatch = (
            ((r[:, 7] > 0.5) != hit)
            | ((r[:, 8] > 0.5) != (nearest < 3.22))
            | (abs(r[:, 0] - dist) > 2e-4)
            | (abs(r[:, 4:7] - rgb).max(1) > 2e-4)
        )
        unresolved += int(mismatch.sum())
    return dict(checked=n, still_wrong=unresolved)


def check_bvh(c, slope, result):
    if result.shape != (c.height, c.width, 12) or not np.isfinite(result).all():
        raise ValueError("invalid device result")
    depth, rgb, hit, shadow, count = reference(c, slope)
    pred = result[:, :, 7] > 0.5
    clip = (result[:, :, 8] > 0.5) != shadow
    de = abs(depth - result[:, :, 0])
    mat = np.max(abs(rgb - result[:, :, 4:7]), 2) > 2e-4
    bad = (hit != pred) | clip | (de > 2e-4) | mat
    dx, dy = axes(c, slope)
    scale = np.sqrt(1 + dx[None, :] ** 2 + dy[:, None] ** 2)
    err = max(
        float(abs(result[:, :, j] - v / scale).max())
        for j, v in enumerate((dx[None, :], dy[:, None], -1.0), 9)
    )
    return dict(
        ok=bool(
            err < 1e-6
            and hit.any()
            and (~hit).any()
            and shadow.any()
            and (hit & ~shadow).any()
            and (count > 1).any()
            and bad.sum() <= bad.size // 10000
        ),
        tested=bad.size,
        allowed_failed_pixels=bad.size // 10000,
        failed_pixels=int(bad.sum()),
        hits=int(hit.sum()),
        multiple=int((count > 1).sum()),
        max_layers=int(count.max()),
        missed=int((hit & ~pred).sum()),
        spurious=int((~hit & pred).sum()),
        occlusion_errors=int(clip.sum()),
        max_depth_error=float(de.max()),
        depth_errors=int((de > 2e-4).sum()),
        material_errors=int(mat.sum()),
        direction_max_error=err,
        examples=np.argwhere(bad)[:8].tolist(),
        emitted=diagnose(c, slope, result, bad) if err < 1e-6 else None,
    )


def build(root):
    s = (root / "folded.py").read_text()
    code = Path(__file__).read_text()
    s = (
        s[: s.index("def reference")]
        + code[code.index("def axes") : code.index("def build")]
        + s[s.index("def tone") :]
    )
    s = (
        s[: s.index("VIEWS =")]
        + """VIEWS = {"left":(-.427,.182),"right":(1.274,-.356),"steep":(-4.183,.731)}
"""
        + s[s.index("SKY =") :]
    )
    s = s.replace("np.array(v, np.float32), ctx.rep", "camera(c,v), ctx.rep")
    a = s.index("        sx, sy = param")
    b = s.index("        trace = rt.optixTrace", a)
    s = (
        s[:a]
        + """        i = jnp.arange(h*width)
        x = param[3 + i % width + offset]
        y = param[3 + w + i // width]
        scale = jnp.sqrt(1 + x*x + y*y)
        rd = (jnp.stack((x,y,-jnp.ones_like(x)), -1)/scale[:,None])[None]
        ro = jnp.broadcast_to(param[:3],rd.shape)
"""
        + s[b:]
    )
    s = s.replace("jnp.full_like(x[None], 3.22*scale)", "(3.22*scale)[None]").replace(
        "clip.hit[..., None]), -1).reshape(1,h,width,9)",
        "clip.hit[..., None],rd), -1).reshape(1,h,width,12)",
    )
    assert (
        "camera(c,v), ctx.rep" in s and "width,12)" in s and "(3.22*scale)[None]" in s
    )
    compile(s, "view", "exec")
    (root / "view.py").write_text(s)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
