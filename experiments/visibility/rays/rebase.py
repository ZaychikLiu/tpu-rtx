"""Build an isolated leaf-local ray origin variant from the pinned kernel."""
from pathlib import Path
from hashlib import sha256
import sys

def changed(source):
    assert sha256(source.encode()).hexdigest() == "1e15fe65c6c3edf0636e23f7bb71edc133340584019329918098f84c2aea9fa8"
    old = "          sx, sy, sz = rox - v0x, roy - v0y, roz - v0z"
    new = """          # Shift once per ray for all leaves in this node to limit cancellation.
          entry = jnp.min(tmin0_eff, axis=1, keepdims=True)
          shift = jnp.where(entry < bd1, entry, 0.0)
          sx = (rox + shift * rdx) - v0x
          sy = (roy + shift * rdy) - v0y
          sz = (roz + shift * rdz) - v0z"""
    term = "          t = f * (e2x * qx + e2y * qy + e2z * qz)"
    assert source.count(old) == source.count(term) == 1
    return source.replace(old,new).replace(term,term.replace("t = f", "t = shift + f"))

if __name__ == "__main__":
    root = Path(sys.argv[1])
    path = root / "tpu_mjx_render/adapters/tpu_optix.py"
    sweep = root / "regular.py"
    before = sha256(path.read_bytes()).hexdigest()
    source = changed(path.read_text())
    compile(source, str(path), "exec")
    assert sweep.read_text().count(before) == 1
    path.write_text(source)
    sweep.write_text(sweep.read_text().replace(before,sha256(path.read_bytes()).hexdigest()))
    if "--held-out" in sys.argv:
        baseline = '(0., 0.), "oblique": (0.57, -0.31), "grazing": (20., 0.017)'
        alternate = '(-0.13, 0.19), "oblique": (-0.42, 1.7), "grazing": (-0.021, -20.)'
        text = sweep.read_text()
        assert text.count(baseline) == text.count("default_rng(1218)") == 1
        sweep.write_text(text.replace(baseline, alternate).replace(
            "default_rng(1218)", "default_rng(93071)"))
