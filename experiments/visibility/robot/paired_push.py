"""Audit a 2 x 2 push experiment on matching tasks and initial RGB images."""

import json
import math
from pathlib import Path
from statistics import median

if __package__:
    from .push_score import audit
else:
    from push_score import audit


def compare(folder, seed, count, limit):
    inputs = {}
    snapshots = {}
    results = {}
    for name in ("behind", "centered"):
        for force in (0, 28):
            with (folder / f"push_{name}_{force}.json").open() as f:
                data = json.load(f)
            report = audit(data, seed, count, limit)
            if (
                data["force"] != force
                or data["settle"] is not (name == "centered")
                or data["chips"] != 2
                or data["device"] != "TPU v4"
            ):
                raise ValueError("unexpected experiment")
            moves = []
            first_actions = {}
            for r in data["rows"]:
                if len(r["actions"]) != r["steps"]:
                    raise ValueError("missing action")
                for a in r["actions"]:
                    if len(a) != 4 or any(
                        type(x) not in (int, float) or not -1 <= x <= 1 for x in a
                    ):
                        raise ValueError("invalid action")
                i = r["i"]
                pair = r["start"], r["goal"]
                if inputs.setdefault(i, pair) != pair:
                    raise ValueError("different tasks")
                if r["policy"] == "idle":
                    if any(any(a) for a in r["actions"]):
                        raise ValueError("nonzero idle command")
                    moves.append(math.dist(r["start"], r["after_impulse"]))
                    continue
                initial = r["observations"][0][1]
                if snapshots.setdefault(i, initial) != initial:
                    raise ValueError("initial frames differ across experiments")
                if first_actions.setdefault(i, r["actions"][:6]) != r["actions"][:6]:
                    raise ValueError("policies diverged before the second frame")
            results[name, str(force)] = dict(
                report=report, median_idle_displacement_m=median(moves)
            )
    return {k + "_" + v: r for (k, v), r in results.items()}


if __name__ == "__main__":
    print(json.dumps(compare(Path(__file__).parent, 905, 50, 100), indent=2))
