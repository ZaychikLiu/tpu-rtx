"""Compensated projection for pinhole rays with dz=-1 and camera z of 1 or 4."""

from pathlib import Path
import hashlib
import inspect
import sys
import textwrap

from intercept import OLD, PIN


def residual(origin, distance, slope, vertex, z, xp):
    # Truncate to 12 significant bits. All four partial products fit FP32.
    def split(x):
        hi = (x.view(xp.int32) & -4096).view(xp.float32)
        return hi, x - hi

    def add(a, b):
        s = a + b
        v = s - a
        return s, (a - (s - v)) + (b - v)

    dh, dl = split(slope)
    zh, zl = split(z)
    product = z * slope
    tail = (((zh * dh - product) + zh * dl) + zl * dh) + zl * dl
    intercept, e = add(origin, distance * slope)
    offset, f = add(intercept, -vertex)
    return (offset - product) + ((e + f) - tail)


def build(root):
    path = root / "tpu_mjx_render/adapters/tpu_optix.py"
    src = path.read_text()
    if hashlib.sha256(src.encode()).hexdigest() != PIN or src.count(OLD) != 1:
        raise ValueError("expected raw slope kernel")
    code = textwrap.indent(inspect.getsource(residual), " " * 10)
    src = src.replace(
        OLD,
        code
        + """          def project(x, y, z):
            return residual(rox, roz, rdx, x, z, jnp), residual(roy, roz, rdy, y, z, jnp)""",
    )
    compile(src, "compensated", "exec")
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
