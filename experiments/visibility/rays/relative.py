"""Scale degeneracy rejection by edge lengths for normalized primary rays."""

from pathlib import Path
import sys, hashlib

PIN = "97b2cd53f7706a6436fd3a4ff3b5f43b7ce37b4a8636c8f3a01560117f9fb207"


PROJECTED = "3d0356687b09757f7230a807cd3d94dfeaf46b5ba8592f4d2b07a2d99b75748b"


def build(root):
    path = root / "tpu_mjx_render/adapters/tpu_optix.py"
    src = path.read_text()
    source = hashlib.sha256(src.encode()).hexdigest()
    if source not in (PIN, PROJECTED):
        raise ValueError("unknown kernel")
    old = "          ok_a = tv & (jnp.abs(a) > 1e-8)"
    new = """          # Unit rays. Use a dimensionless cutoff scaled by triangle edges.
          m1 = jnp.maximum(jnp.maximum(jnp.abs(e1x),jnp.abs(e1y)),jnp.abs(e1z))
          m2 = jnp.maximum(jnp.maximum(jnp.abs(e2x),jnp.abs(e2y)),jnp.abs(e2z))
          ok_a = tv & (jnp.abs(a) > jnp.maximum(1e-30, 1e-6*m1*m2))"""
    assert src.count(old) == 1
    src = src.replace(old, new)
    compile(src, "relative", "exec")
    path.write_text(src)
    pin = hashlib.sha256(src.encode()).hexdigest()
    for name in ("near", "view"):
        p = root / (name + ".py")
        text = p.read_text()
        if text.count(source) != 1:
            raise ValueError("unexpected script digest")
        p.write_text(text.replace(source, pin))
    print(pin, flush=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
