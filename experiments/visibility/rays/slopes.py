"""Trace rays with dz=-1, keeping depth limits and determinant units consistent."""

from pathlib import Path
import hashlib
import sys

PIN = "9656ab76cf384e37afe2e7dd42105479f347eec46c411a41615196b5be8059e6"


def replace(src, old, new):
    if src.count(old) != 1:
        raise ValueError(old)
    return src.replace(old, new)


def transform(src, near):
    src = replace(
        src, "-jnp.ones_like(x)), -1)/scale[:,None]", "-jnp.ones_like(x)), -1)"
    )
    if near:
        src = replace(src, "(128.-3*scale)[None]", "(128./scale-3.)[None]")
        src = replace(src, "(.22*scale)[None]", "jnp.full_like(x[None], .22)")
        src = replace(src, "trace.dist+3*scale[None]", "(trace.dist+3.)*scale[None]")
    else:
        src = replace(src, "jnp.full_like(x[None], 128.)", "(128./scale)[None]")
        src = replace(src, "(3.22*scale)[None]", "jnp.full_like(x[None], 3.22)")
        src = replace(
            src,
            "trace.dist[..., None]",
            "jnp.where(trace.hit,trace.dist*scale[None],128.)[...,None]",
        )
    # Output the actual raw rays. Compare their normalized directions to the ideal.
    src = replace(
        src,
        "    err = max(",
        """    raw = result[:,:,9:12].astype(float)
    if not np.all(raw[:,:,2] == -1.):
        raise ValueError("expected dz=-1")
    unit = raw / np.linalg.norm(raw,axis=2,keepdims=True)
    err = max(""",
    )
    src = replace(src, "result[:, :, j] - v / scale", "unit[:, :, j-9] - v / scale")
    depth = "(nearest+3.)" if near else "nearest"
    return replace(src, "-" + depth + " / rz", depth + " * np.sqrt(rx*rx+ry*ry+rz*rz)")


def build(root):
    kernel = root / "tpu_mjx_render/adapters/tpu_optix.py"
    src = kernel.read_text()
    if hashlib.sha256(src.encode()).hexdigest() != PIN:
        raise ValueError("unknown combined kernel")
    src = replace(
        src,
        "# Unit rays. Use a dimensionless cutoff scaled by triangle edges.",
        "# Scale the cutoff for unnormalized rays as well as triangle edges.",
    )
    src = replace(src, "1e-6*m1*m2", "1e-6*m1*m2*jnp.sqrt(rdx*rdx+rdy*rdy+rdz*rdz)")
    compile(src, "slopes", "exec")
    pin = hashlib.sha256(src.encode()).hexdigest()
    for name in ("near", "view"):
        p = root / (name + ".py")
        text = replace(transform(p.read_text(), name == "near"), PIN, pin)
        compile(text, name, "exec")
        p.write_text(text)
    kernel.write_text(src)
    print(pin, flush=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
