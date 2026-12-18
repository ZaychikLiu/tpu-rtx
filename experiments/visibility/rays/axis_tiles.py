"""Load two contiguous 1-D raster axes per camera component, then broadcast."""

from pathlib import Path
import sys


def build(root):
    for name in ("view", "near"):
        path = root / (name + ".py")
        s = path.read_text()
        a = s.index("        i = jnp.arange(h*width)")
        b = s.index("        scale = jnp.sqrt", a)
        s = (
            s[:a]
            + """        def axis_pair(base):
            xx = jax.lax.dynamic_slice_in_dim(param, base+offset, width)
            yy = param[base+w:base+w+h]
            return (jnp.broadcast_to(xx[None,:], (h,width)).reshape(-1),
                    jnp.broadcast_to(yy[:,None], (h,width)).reshape(-1))
        x,y = axis_pair(3)
"""
            + s[b:]
        )
        if name == "near":
            a = s.index("        px=param[")
            b = s.index("        ro=jnp.stack", a)
            s = s[:a] + "        px,py = axis_pair(3+w+h)\n" + s[b:]
        compile(s, "tiled", "exec")
        path.write_text(s)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
