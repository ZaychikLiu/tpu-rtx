"""Folded surface oracle for the pinned, rebased TPU-RTX sweep."""

from pathlib import Path
import sys
import numpy as np


def profile(n):
    x = np.linspace(-1.53, 1.53, n + 1, dtype=np.float32)
    z = 0.48 + 0.27 * np.cos(13 * x) + 0.12 * np.sin(21 * x)
    color = np.array([[0.6, 0.2, 0.1], [0.1, 0.4, 0.7]], np.float32)[np.arange(n) % 2]
    return x, z, color


def geometry(c):
    n = c.grid
    x, z, color = profile(n)
    v = np.empty((n + 1, n + 1, 3), np.float32)
    v[:, :, 0] = x
    v[:, :, 1] = np.linspace(-1.5, 1.5, n + 1)[:, None]
    v[:, :, 2] = z
    origin = np.arange((n + 1) ** 2, dtype=np.int32).reshape(n + 1, n + 1)[:-1, :-1]
    offsets = np.array([[0, 1, n + 2], [0, n + 2, n + 1]], np.int32)
    f = origin[:, :, None, None] + offsets
    return (
        v.reshape(-1, 3),
        f.reshape(-1, 3),
        np.tile(np.repeat(color, 2, axis=0), (n, 1)),
    )


def reference(c, slope):
    sx, sy = slope
    assert sy == 0
    x, z, color = profile(c.grid)
    x, z = x.astype(float), z.astype(float)
    # A ray touches (x_i + u dx, z_i + u dz) when x_i + u dx = p + sx(1-z_i-u dz).
    p = ((np.arange(c.width) + 0.5) / c.width - 0.5) * 4.2 + 0.0137
    u = (p[:, None] - x[:-1] + sx * (1 - z[:-1])) / (np.diff(x) + sx * np.diff(z))
    candidate = (u >= 0) & (u < 1)
    peak = np.where(candidate, z[:-1] + u * np.diff(z), -np.inf)
    winner = peak.argmax(1)
    highest = peak.max(1)
    y = ((np.arange(c.height) + 0.5) / c.height - 0.5) * 3.6 - 0.0093
    hit = (abs(y[:, None]) <= 1.5) & np.isfinite(highest)
    scale = np.hypot(1, sx)
    depth = np.where(hit, (4 - highest) * scale, 128.0)
    rgb = np.where(hit[:, :, None], color[winner], 0.0)
    count = np.where(hit, candidate.sum(1), 0)
    return depth, rgb, hit, hit & (depth < 3.22 * scale), count


def check_bvh(c, slope, result):
    depth, rgb, hit, shadow, count = reference(c, slope)
    miss = (result[:, :, 7] > 0.5) != hit
    clip = (result[:, :, 8] > 0.5) != shadow
    de = np.abs(result[:, :, 0] - depth)
    material = np.max(abs(result[:, :, 4:7] - rgb), axis=2) > 2e-4
    bad = miss | clip | (de > 2e-4) | material
    return dict(
        ok=bool(
            np.isfinite(result).all()
            and hit.any()
            and (~hit).any()
            and shadow.any()
            and (hit & ~shadow).any()
            and (slope[0] == 0 or (count > 1).any())
            and bad.sum() <= bad.size // 10000
        ),
        tested=bad.size,
        failed_pixels=int(bad.sum()),
        allowed_failed_pixels=bad.size // 10000,
        hits=int(hit.sum()),
        multiple=int((count > 1).sum()),
        max_layers=int(count.max()),
        hit_errors=int(miss.sum()),
        occlusion_errors=int(clip.sum()),
        depth_errors=int((de > 2e-4).sum()),
        max_depth_error=float(de.max()),
        material_errors=int(material.sum()),
        examples=np.argwhere(bad)[:8].tolist(),
    )


def build(root):
    path = root / "regular.py"
    source = path.read_text()
    assert "97b2cd53f7706a6436fd3a4ff3b5f43b7ce37b4a8636c8f3a01560117f9fb207" in source
    script = Path(__file__).read_text()
    patch = script[script.index("def profile") : script.index("def build")]
    source = (
        source[: source.index("def planes")]
        + patch
        + source[source.index("def tone") :]
    )
    source = source.replace("(0.57, -0.31)", "(.7,0.)").replace(
        "(20., 0.017)", "(9.,0.)"
    )
    source = source.replace(
        'Case("hd-bvh", 1920, 1080, 256, 8)', 'Case("hd-bvh", 1920, 1080, 1024, 1)'
    )
    source = source.replace(
        'Case("4k-bvh", 3840, 2160, 512, 8)', 'Case("4k-bvh", 3840, 2160, 2048, 1)'
    )
    source = source.replace(
        "choices = {c.name: c for c in STAGES}",
        "choices = {c.name: c for c in STAGES if c.layers == 1}",
    )
    source = source.replace(
        'cli.add_argument("--only", choices=choices)',
        'cli.add_argument("--only", choices=choices,default="hd-bvh")',
    )
    source = source.replace("3.63*scale", "3.22*scale")
    (root / "folded.py").write_text(source)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
