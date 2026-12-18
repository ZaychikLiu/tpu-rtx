"""Validate per-step evidence, matching the previous host task schedules."""

from collections import Counter
import json
import math
from pathlib import Path
import statistics
import sys

MODES = ("frozen", "stereo", "rescue")
ACCEPT = {"01", "02", "12"}


def audit(data, reference):
    n = data["n"]
    if data["cameras"] != ["topview", "corner2", "corner"] or not data[
        "device"
    ].startswith("TPU"):
        raise ValueError("unexpected device or cameras")
    if not 1 <= n <= 50 or data["batch"] <= 0 or n % data["batch"]:
        raise ValueError("invalid batch")
    schedule = {x["seed"]: x["rows"] for x in reference}
    if {r["seed"] for r in data["runs"]} != set(schedule):
        raise ValueError("missing or unexpected evaluation seed")
    chips = data.get("chips", 1)
    if chips < 1 or data["batch"] % chips:
        raise ValueError("invalid sharding")
    if chips > 1:
        err = data["max_errors"]
        times = data["single_ms"]
        if (
            len(err) != 7
            or len(times) != 7
            or any(not 0 <= x <= 1e-5 for x in err)
            or any(not math.isfinite(x) or x <= 0 for x in times)
        ):
            raise ValueError("invalid sharding comparison")
    report = {}
    batches = 0
    for run in data["runs"]:
        seed = run["seed"]
        if seed in report:
            raise ValueError("duplicate seed")
        rows = run["rows"]
        if Counter((r["i"], r["policy"]) for r in rows) != Counter(
            (i, m) for m in MODES for i in range(n)
        ):
            raise ValueError("incomplete pairing")
        hashes = {}
        counts = {}
        for mode in MODES:
            part = sorted(
                (r for r in rows if r["policy"] == mode), key=lambda r: r["i"]
            )
            for k in range(0, n, data["batch"]):
                batches += max(
                    len(r["observations"]) for r in part[k : k + data["batch"]]
                )
            decisions = Counter()
            for r in part:
                i = r["i"]
                if any(r[f] != schedule[seed][i][f] for f in ("i", "j", "switch")):
                    raise ValueError("schedule mismatch")
                if (
                    type(r["success"]) is not bool
                    or not r["switch"] < r["steps"] <= 100
                ):
                    raise ValueError("invalid episode")
                obs = r["observations"]
                expected = [0] if mode == "frozen" else list(range(0, r["steps"], 6))
                if [t for t, _, _ in obs] != expected:
                    raise ValueError("unexpected sampling")
                if hashes.setdefault(i, obs[0][2]) != obs[0][2]:
                    raise ValueError("different initial render")
                if len(obs) > 1 and len(set(x[2] for x in obs)) == 1:
                    raise ValueError("static replay")
                if any(
                    len(row[2]) != 16
                    or any(c not in "0123456789abcdef" for c in row[2])
                    for row in obs
                ):
                    raise ValueError("bad image digest")
                reasons = [x[1] for x in obs]
                if data.get("dropout") and any(
                    str(i % 2) in reason for reason in reasons[1:]
                ):
                    raise ValueError("used blocked camera")
                allowed = ACCEPT if mode == "rescue" else {"01"}
                if set(reasons) - allowed - {"hidden", "skew", "geometry"} or r[
                    "accepted"
                ] != sum(x in allowed for x in reasons):
                    raise ValueError("inconsistent observation")
                decisions.update(reasons)
            hits = sum(r["success"] for r in part)
            if hits != run["counts"][mode]:
                raise ValueError("bad score")
            counts[mode] = dict(
                hits=hits,
                failures=[r["i"] for r in part if not r["success"]],
                observations=dict(decisions),
            )
        report[seed] = counts
    times = data["batch_ms"]
    if len(times) != batches or any(not math.isfinite(t) or t <= 0 for t in times):
        raise ValueError("bad timing")
    return dict(
        results=report,
        batches=batches,
        first_ms=times[0],
        median_ms=statistics.median(times[1:]),
        p95_ms=sorted(times[1:])[math.ceil(0.95 * (len(times) - 1)) - 1],
    )


if __name__ == "__main__":
    ref = json.loads(Path(__file__).with_name("checked.json").read_text())
    print(json.dumps(audit(json.loads(Path(sys.argv[1]).read_text()), ref), indent=2))
