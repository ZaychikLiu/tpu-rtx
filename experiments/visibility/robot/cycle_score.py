"""Reconstruct track cycles from episode lengths before summarizing latency."""

import argparse
import json
import math
from statistics import median

if __package__:
    from . import push_score
else:
    import push_score


def summarize(rows):
    times = sorted(r["total_ms"] for r in rows)
    n = len(times)
    return {
        "cycles": n,
        "median_ms": median(times) if n else None,
        "p95_ms": times[(95 * n - 1) // 100] if n else None,
        "max_ms": max(times, default=None),
        "over_75_ms": sum(t > 75 for t in times),
        "render_median_ms": median(r["render_ms"] for r in rows) if n else None,
    }


def audit(data, seed, count, steps):
    push_score.audit(data, seed, count, steps)
    batch, size, cycles = data.get("batch"), data.get("size"), data.get("cycles")
    if not (
        type(batch) is int
        and batch > 0
        and count % batch == 0
        and type(size) is int
        and size in (96, 128, 192)
        and isinstance(cycles, list)
    ):
        raise ValueError("invalid batch, size or cycle list")
    ends = {r["i"]: r["steps"] for r in data["rows"] if r["policy"] == "track"}
    pending = {}
    for first in range(0, count, batch):
        group = [ends[i] for i in range(first, first + batch)]
        for t in range(0, max(group), 6):
            pending[first, t] = (
                sum(n > t for n in group),
                min(6, max(group) - t),
                min(group) >= t + 6,
            )

    complete, full = [], []
    renders = data.get("batch_ms")
    if not isinstance(renders, list) or len(renders) != count // batch + len(pending):
        raise ValueError("missing renderer timings")
    if any(
        type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in renders
    ):
        raise ValueError("invalid renderer timing")
    for index, row in enumerate(cycles):
        if not isinstance(row, dict) or any(
            type(row.get(k)) is not int for k in ("first", "t", "active", "ticks")
        ):
            raise ValueError("malformed cycle")
        if next(iter(pending), None) != (row["first"], row["t"]):
            raise ValueError("out of order cycle")
        expected = pending.pop((row["first"], row["t"]), None)
        if not expected or expected[:2] != (row["active"], row["ticks"]):
            raise ValueError("duplicate or inconsistent cycle")
        times = [row.get(k) for k in ("render_ms", "vision_ms", "total_ms")]
        if not all(
            type(v) in (int, float) and math.isfinite(v) and v > 0 for v in times
        ):
            raise ValueError("invalid duration")
        # One extra frozen render precedes tracking in each batch.
        if renders[index + 1 + row["first"] // batch] > times[0] + 1e-6:
            raise ValueError("nested renderer timing exceeds cycle render")
        if times[0] + times[1] > times[2] + 1e-6:
            raise ValueError("duration exceeds total")
        if row["ticks"] == 6:
            complete.append(row)
            if expected[2]:
                full.append(row)
    if pending:
        raise ValueError("missing cycles")
    return {"complete": summarize(complete), "full_load": summarize(full)}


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
