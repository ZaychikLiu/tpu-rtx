"""Probe signed projected edge functions on near-plane rays with negative dz."""

from pathlib import Path
import sys, hashlib

PIN = "97b2cd53f7706a6436fd3a4ff3b5f43b7ce37b4a8636c8f3a01560117f9fb207"


def build(root):
    path = root / "tpu_mjx_render/adapters/tpu_optix.py"
    src = path.read_text()
    assert hashlib.sha256(src.encode()).hexdigest() == PIN
    old = "(u >= 0.0) & (v >= 0.0) & ((u + v) <= 1.0)"
    assert src.count(old) == 1
    predicate = """          # Test only the near-plane pinhole workload, where dz stays away from zero.
          def project(x, y, z):
            dz = z - roz
            return (x - rox) * rdz - dz * rdx, (y - roy) * rdz - dz * rdy
          ax, ay = project(v0x, v0y, v0z)
          bx, by = project(v0x+e1x, v0y+e1y, v0z+e1z)
          cx, cy = project(v0x+e2x, v0y+e2y, v0z+e2z)
          e0 = bx*cy - by*cx
          e1 = cx*ay - cy*ax
          e2 = ax*by - ay*bx
          inside = ((e0 >= 0.) & (e1 >= 0.) & (e2 >= 0.)) | ((e0 <= 0.) & (e1 <= 0.) & (e2 <= 0.))
"""
    src = src.replace(
        "          hit_t = ok_a & " + old, predicate + "          hit_t = ok_a & inside"
    )
    assert old not in src
    compile(src, "projected", "exec")
    path.write_text(src)
    pin = hashlib.sha256(src.encode()).hexdigest()
    for name in ("near", "view"):
        p = root / (name + ".py")
        p.write_text(p.read_text().replace(PIN, pin))
    print(pin, flush=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
