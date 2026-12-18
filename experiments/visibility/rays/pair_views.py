"""Rerun both projection paths on one host, including held-out pinholes."""

from pathlib import Path
import sys, subprocess, json, hashlib


STRESS = {
    "tilt": (-1.913, 1.709),
    "rise": (2.351, -2.415),
    "wide": (-6.237, 0.918),
}


def run(root, case, fresh=False, stress=False, strict=False):
    if stress and fresh:
        raise ValueError("select one validation set")
    large = case == "8k-bvh"
    configs = {
        "validation": {
            "high": (0.639, -0.417),
            "low": (-1.751, 0.094),
            "edge": (5.371, -0.823),
        }
    }
    if fresh:
        configs["validation"] = {
            "south": (-0.579, -0.352),
            "north": (1.988, 0.436),
            "rim": (-5.147, -0.654),
        }
    if stress:
        configs["validation"] = STRESS
    for script in ("near", "view"):
        src = (root / (script + ".py")).read_text()
        if large:
            old = 'Case("8k-bvh", 7680, 4320, 1024, 8)'
            assert src.count(old) == 1
            src = src.replace(old, 'Case("8k-bvh", 7680, 4320, 4096, 1)')
        a, b = src.index("VIEWS ="), src.index("SKY =")
        for group, views in configs.items():
            path = root / (script + "_" + group + ".py")
            path.write_text(src[:a] + "VIEWS = " + repr(views) + "\n" + src[b:])
    ok = True
    order = ("view", "near", "near_validation", "view_validation")
    for name in order[2:] if large else order:
        p = subprocess.run(
            [
                sys.executable,
                str(root / (name + ".py")),
                "--only",
                case,
                "--stage-s",
                "345" if large else "175",
                "--budget-s",
                "360" if large else "180",
            ],
            text=True,
            stdout=subprocess.PIPE,
        )
        report = json.loads(p.stdout)
        report["trial"] = name
        report["camera_sha256"] = hashlib.sha256(
            (root / (name + ".py")).read_bytes()
        ).hexdigest()
        print(json.dumps(report, allow_nan=False), flush=True)
        if report["stages"][0]["status"] not in ("passed", "failed"):
            raise RuntimeError("invalid trial")
        # Baseline quality failures are data. Keep the candidate gate binding.
        if (name.startswith("near") or strict) and not report["ok"]:
            ok = False
    return ok


if __name__ == "__main__":
    sys.exit(
        0
        if run(
            Path(sys.argv[1]),
            sys.argv[2],
            "--fresh" in sys.argv,
            "--stress" in sys.argv,
            "--strict" in sys.argv,
        )
        else 1
    )
