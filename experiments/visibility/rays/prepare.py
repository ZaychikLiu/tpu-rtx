"""Build in an empty directory, leaving the original TPU-RTX checkout untouched."""

import argparse
from pathlib import Path
import subprocess
import sys


def prepare(upstream, work, variant="base"):
    if not (upstream / "tpu_mjx_render" / "adapters" / "tpu_optix.py").is_file():
        raise ValueError("missing upstream kernel")
    here = Path(__file__).resolve().parent
    work.mkdir(parents=True, exist_ok=False)
    for command in (
        ["tie_probe.py", here / "ray_sweep.py", upstream, "variant"],
        ["rebase.py", "variant"],
        ["folds.py", "variant"],
        ["perspective.py", "variant"],
        ["near_plane.py", "variant"],
    ):
        subprocess.run(
            [sys.executable, "-B", here / command[0], *command[1:]],
            cwd=work,
            check=True,
        )
    for extra in {
        "base": [],
        "edges": ["edges"],
        "tiled": ["edges", "axis_tiles"],
        "relative": ["relative"],
        "combined": ["edges", "relative", "axis_tiles"],
        "slopes": ["edges", "relative", "axis_tiles", "slopes"],
        "focus": ["edges", "relative", "axis_tiles", "slopes", "focus"],
        "control": ["edges", "relative", "axis_tiles", "slopes", "focus", "columns"],
        "compensated": [
            "edges",
            "relative",
            "axis_tiles",
            "slopes",
            "focus",
            "compensated",
            "columns",
        ],
        "intercept": [
            "edges",
            "relative",
            "axis_tiles",
            "slopes",
            "focus",
            "intercept",
        ],
    }[variant]:
        subprocess.run(
            [sys.executable, "-B", here / (extra + ".py"), "variant"],
            cwd=work,
            check=True,
        )
    return work / "variant"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("upstream", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument(
        "--variant",
        choices=(
            "base",
            "edges",
            "tiled",
            "relative",
            "combined",
            "slopes",
            "focus",
            "control",
            "compensated",
            "intercept",
        ),
        default="base",
    )
    a = p.parse_args()
    print(prepare(a.upstream.resolve(), a.work.resolve(), a.variant))
