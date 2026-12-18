"""Start primary rays at the pinhole camera near plane. Mesh must lie behind it."""

from pathlib import Path
import sys


def build(root):
    s = (root / "view.py").read_text()

    def change(before, after):
        nonlocal s
        if s.count(before) != 1:
            raise ValueError(before)
        s = s.replace(before, after)

    change(
        "return np.r_[[-3 * slope[0], -3 * slope[1], 4.0], dx, dy].astype(np.float32)",
        """px,py=axes(c,(0.,0.))
    return np.r_[[0.,0.,1.],dx,dy,3*px,3*py].astype(np.float32)""",
    )
    change(
        "verts, faces, colors = geometry(c)",
        """verts, faces, colors = geometry(c)
    if not np.max(verts[:,2]) < 1:
        raise ValueError("geometry in front of near plane")""",
    )
    change(
        "ro = jnp.broadcast_to(param[:3],rd.shape)",
        """px=param[3+w+h+i%width+offset]
        py=param[3+2*w+h+i//width]
        ro=jnp.stack((px,py,jnp.ones_like(px)),-1)[None]""",
    )
    change("jnp.full_like(x[None], 128.)", "(128.-3*scale)[None]")
    change("(3.22*scale)[None]", "(.22*scale)[None]")
    change(
        "trace.dist[..., None]",
        "jnp.where(trace.hit,trace.dist+3*scale[None],128.)[...,None]",
    )
    change(
        "ox, oy = camera(c, slope)[:2].astype(float)",
        "param = camera(c,slope).astype(float)",
    )
    change(
        "rx, ry, rz = r[:, 9:12].astype(float).T",
        """rx, ry, rz = r[:, 9:12].astype(float).T
        selection=slice(start,min(n,start+256))
        ox=param[3+c.width+c.height+cols[selection],None]
        oy=param[3+2*c.width+c.height+rows[selection],None]""",
    )
    change("dx * (4 - z[:-1])", "dx * (1 - z[:-1])")
    change("d = 4 - z[:-1] - u * np.diff(z)", "d = 1 - z[:-1] - u * np.diff(z)")
    change("-nearest / rz", "-(nearest+3.) / rz")
    change("nearest < 3.22", "nearest < .22")
    compile(s, "near", "exec")
    (root / "near.py").write_text(s)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
