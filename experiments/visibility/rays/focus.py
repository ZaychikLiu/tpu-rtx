"""Preserve intersection with a fixed z=0.5 plane when rounding a ray origin."""

from pathlib import Path
import sys


def focused(origin, direction, span):
    import numpy as np

    if span <= 0:
        raise ValueError("focus must be forward")
    return (
        direction + (origin - np.asarray(origin, dtype=np.float32).astype(float)) / span
    )


def build(root):
    code = Path(__file__).read_text()
    function = code[code.index("def focused") : code.index("def build")]
    for name in ("near", "view"):
        path = root / (name + ".py")
        src = path.read_text()
        a = src.index("def camera")
        b = src.index("def reference", a)
        if name == "near":
            params = """    px,py=axes(c,(0.,0.))
    dx=focused(3*px,dx,0.5)
    dy=focused(3*py,dy,0.5)
    return np.r_[[0.,0.,1.],dx,dy,3*px,3*py].astype(np.float32)
"""
        else:
            params = """    ox,oy=-3*slope[0],-3*slope[1]
    dx=focused(ox,dx,3.5)
    dy=focused(oy,dy,3.5)
    return np.r_[[ox,oy,4.],dx,dy].astype(np.float32)
"""
        if "expected dz=-1" not in src:
            raise ValueError("raw slopes required")
        src = (
            src[:a]
            + function
            + "def camera(c,slope):\n    dx,dy=axes(c,slope)\n"
            + params
            + "\n\n"
            + src[b:]
        )
        compile(src, name, "exec")
        path.write_text(src)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
