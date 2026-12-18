"""Project from the z=0 intercept for raw dz=-1 rays. Preserve the full interval."""

import hashlib
from pathlib import Path
import sys

PIN = "29cfc115689976f6419820c27ac00278fd9668b8e1d88eb06ad77e4f47d9a959"
OLD = """          def project(x, y, z):
            dz = z - roz
            return (x - rox) * rdz - dz * rdx, (y - roy) * rdz - dz * rdy"""
NEW = """          # Camera z is 1 or 4 and dz=-1. Multiplication by roz is exact.
          # Subtract the large terms once per ray, before projecting vertices.
          ix, iy = (rox + roz*rdx, roy + roz*rdy)
          def project(x, y, z):
            return (ix - x) - z * rdx, (iy - y) - z * rdy"""


def build(root):
    path = root / "tpu_mjx_render/adapters/tpu_optix.py"
    src = path.read_text()
    if hashlib.sha256(src.encode()).hexdigest() != PIN or src.count(OLD) != 1:
        raise ValueError("expected raw slope kernel")
    src = src.replace(OLD, NEW)
    compile(src, "intercept", "exec")
    pin = hashlib.sha256(src.encode()).hexdigest()
    for name in ("view", "near"):
        p = root / (name + ".py")
        text = p.read_text()
        if text.count(PIN) != 1 or "expected dz=-1" not in text:
            raise ValueError("expected raw camera")
        p.write_text(text.replace(PIN, pin))
    path.write_text(src)
    print(pin, flush=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
