"""Audit paired Meta-World push-v3 logs. Uses only the standard library."""

import argparse
import json
import math
import re
from itertools import product
from statistics import median

POLICIES = ("idle", "frozen", "track")


def integer(value, low, high):
    return type(value) is int and low <= value <= high


def point(value):
    if not (
        isinstance(value, list)
        and len(value) == 3
        and all(type(v) in (int, float) and math.isfinite(v) for v in value)
    ):
        raise ValueError("expected three finite coordinates")
    return value


def verify_observations(obs, policy, steps, i, hashes):
    ticks = {"idle": [], "frozen": [0], "track": range(0, steps, 6)}[policy]
    if not isinstance(obs, list) or len(obs) != len(ticks):
        raise ValueError("unexpected observation count")
    for entry, tick in zip(obs, ticks):
        if not isinstance(entry, list) or len(entry) != 2:
            raise ValueError("malformed observation")
        t, digest = entry
        if type(t) is not int or t != tick:
            raise ValueError("unexpected observation time")
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("invalid sha256")
        if t == 0 and hashes.setdefault(i, digest) != digest:
            raise ValueError("different initial images")


def audit(data, seed, count, steps):
    if not (
        integer(seed, 0, 2**32 - 1)
        and integer(count, 1, 50)
        and integer(steps, 1, 500)
        and isinstance(data, dict)
    ):
        raise ValueError("invalid schedule or result")
    for key, expected in (("seed", seed), ("count", count), ("limit", steps)):
        if type(data.get(key)) is not int or data[key] != expected:
            raise ValueError(f"unexpected {key}")
    for key in ("device", "renderer"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f"invalid {key}")
    pending = set(product(range(count), POLICIES))
    if not isinstance(data.get("rows"), list) or len(data["rows"]) != len(pending):
        raise ValueError("incomplete schedule")

    hashes, groups = {}, {p: [] for p in POLICIES}
    bounds = {}
    for row in data["rows"]:
        if not isinstance(row, dict) or not row:
            raise ValueError("invalid row")
        i, p = row.get("i"), row.get("policy")
        if not integer(i, 0, count - 1) or p not in POLICIES or (i, p) not in pending:
            raise ValueError("duplicate or unexpected episode")
        pending.remove((i, p))
        n, contacts = row.get("steps"), row.get("contacts")
        if not integer(n, 1, steps) or not integer(contacts, 0, n):
            raise ValueError("invalid step or contact count")
        verify_observations(row.get("observations"), p, n, i, hashes)

        start, goal, final = (point(row.get(k)) for k in ("start", "goal", "final"))
        for j, coord in enumerate(start + goal):
            low, high = bounds.get((i, j), (coord, coord))
            low, high = min(low, coord), max(high, coord)
            if high - low > 1e-6:
                raise ValueError("unpaired positions")
            bounds[i, j] = low, high
        initial, distance = math.dist(start, goal), math.dist(final, goal)
        if not math.isfinite(initial) or initial < 0.14 or not math.isfinite(distance):
            raise ValueError("invalid distance")
        success = distance <= 0.05
        if row.get("success") is not success:
            raise ValueError("incorrect success flag")
        groups[p].append((i, contacts > 0, distance, success))

    report = {}
    for p, trials in groups.items():
        anomalies = sorted(i for i, c, _, s in trials if s and not c)
        report[p] = {
            "successes": sum(s for _, _, _, s in trials),
            "contact_successes": sum(c and s for _, c, _, s in trials),
            "contact_episodes": sum(c for _, c, _, _ in trials),
            "success_without_contact": anomalies,
            "median_final_distance_m": median(d for _, _, d, _ in trials),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("result")
    for option in ("--seed", "--count", "--steps"):
        parser.add_argument(option, required=True, type=int)
    args = parser.parse_args()
    with open(args.result, encoding="utf-8") as f:
        print(
            json.dumps(audit(json.load(f), args.seed, args.count, args.steps), indent=2)
        )
