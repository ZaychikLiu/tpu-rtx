"""Reconstruct actions independently from the recorded RGB estimates and clock."""

import gzip
import json
from math import dist, isfinite, ceil
from pathlib import Path
import re
from statistics import median
import sys
import numpy as np

if __package__:
    from .timeline import ADAPT, LIMITS, MODES, DT, STEPS, events
else:
    from timeline import ADAPT, LIMITS, MODES, DT, STEPS, events


def require(cond):
    if not cond:
        raise ValueError("invalid wall-clock trace")


def percentile(x):
    return round(sorted(x)[ceil(0.95 * len(x)) - 1], 3)


def validate_clock(ticks, frames):
    require(frames[0]["source"] == 0 and frames[-1]["used"] is None)
    incoming = {}
    for index, f in enumerate(frames):
        src = f["source"]
        require(0 <= src < STEPS and len(f["result"]) == 4)
        require(
            ticks[src][0] <= f["submit"] <= ticks[src][2][0][0]
            and f["submit"] <= f["ready"]
            and isfinite(f["ready"])
        )
        if index + 1 < len(frames):
            used = f["used"]
            require(src < used < STEPS and used == frames[index + 1]["source"])
            require(f["ready"] <= frames[index + 1]["submit"])
            incoming[used] = f
        for digest, why, target in f["result"]:
            require(re.fullmatch("[0-9a-f]{64}", digest) is not None)
            if target is not None:
                require(
                    why in ("01", "02", "12")
                    and len(target) == 3
                    and all(map(isfinite, target))
                )
            else:
                require(why in ("skew", "hidden", "geometry"))
    previous = 0.0
    for t, (start, end, lanes) in enumerate(ticks):
        times = [start, *[a[0] for a in lanes], end]
        require(
            len(lanes) == 4
            and times == sorted(times)
            and isfinite(end)
            and start >= max(t * DT - 1e-6, previous)
        )
        previous = end
    return incoming


def analyze(record):
    ticks = record["ticks"]
    frames = record["frames"]
    mode = record["mode"]
    schedule = record["schedule"]
    require(
        len(ticks) == STEPS and len(schedule) == 4 and mode in MODES + LIMITS + ADAPT
    )
    incoming = validate_clock(ticks, frames)
    rows = []
    for k, (i, j, sw) in enumerate(schedule):
        require(0 <= i < 50 and 0 <= j < 50 and i != j and 6 <= sw < 14)
        move, stop, resume = events(i, sw)
        anchor = ticks[stop - 1][2][k][3]
        drift = old_move = old_resume = 0
        hand = np.array([0.0, 0.6, 0.155])
        first = None
        last_ok = []
        for t, (_, _, lanes) in enumerate(ticks):
            sent, source, action, pos, hit = lanes[k]
            require(len(pos) == 3 and all(map(isfinite, pos)) and type(hit) is bool)
            paused = stop <= t < resume
            floor = (
                resume
                if mode != "hold" and t >= resume
                else move
                if mode in LIMITS + ADAPT and t >= move
                else 0
            )
            expected = None
            target = None
            if not paused:
                for u in reversed(incoming):
                    f = incoming[u]
                    if (
                        u <= t
                        and f["source"] >= floor
                        and f["result"][k][2] is not None
                    ):
                        expected = f["source"]
                        target = f["result"][k][2]
                        break
            require(source == expected)
            direction = (
                np.zeros(3)
                if target is None
                else np.clip(20 * (np.asarray(target) - hand), -1, 1)
            )
            if mode == "area80":
                direction = np.clip(direction, -0.8, 0.8)
            if mode.startswith("cap"):
                cap = int(mode[3:]) / 100
                direction = np.clip(direction, -cap, cap)
            require(np.array_equal(action, np.r_[direction, 0.0].astype(np.float32)))
            hand += 0.01 * direction
            moving = any(action)
            if paused:
                require(not moving)
                drift = max(drift, dist(pos, anchor))
            if move <= t < stop and moving and source < move:
                old_move += 1
            if t >= resume:
                if moving and source < resume:
                    old_resume += 1
                if source is not None and source >= resume and first is None:
                    first = 1000 * (sent - ticks[resume][0])
                last_ok.append(hit and source is not None and source >= resume)
        rows.append(
            dict(
                i=i,
                old_move=old_move,
                old_resume=old_resume,
                drift=1000 * drift,
                first=first,
                stable=all(last_ok[-5:]),
                reached=any(last_ok),
            )
        )
    return rows


def audit(data):
    n = data["count"]
    require(4 <= n <= 48 and n % 4 == 0 and 0 <= data["replay_max"] <= 1e-6)
    modes = tuple(data.get("modes", MODES))
    require(modes in (MODES, LIMITS, ADAPT))
    records = data["records"]
    info = data["info"]
    require(info["device"].startswith("TPU") and info["mesh_instances"] > 0)
    require(len(info["batch_ms"]) == 1 + sum(len(r["frames"]) for r in records))
    require(all(t > 0 and isfinite(t) for t in info["batch_ms"]))
    require(len(records) == n // 4 * len(modes))
    for b in range(n // 4):
        i = b * len(modes)
        shift = b % len(modes)
        require(
            tuple(r["mode"] for r in records[i : i + len(modes)])
            == modes[shift:] + modes[:shift]
        )
    summary = {}
    for mode in modes:
        group = [r for r in records if r["mode"] == mode]
        require([s[0] for r in group for s in r["schedule"]] == list(range(n)))
        rows = [x for r in group for x in analyze(r)]
        if mode == modes[0]:
            schedules = [r["schedule"] for r in group]
            first = [[v[0] for v in r["frames"][0]["result"]] for r in group]
        else:
            require(schedules == [r["schedule"] for r in group])
            require(first == [[v[0] for v in r["frames"][0]["result"]] for r in group])
        late = [
            1000 * (end - (t + 1) * DT)
            for r in group
            for t, (_, end, _) in enumerate(r["ticks"])
        ]
        delays = [x["first"] for x in rows if x["first"] is not None]
        ages = [
            1000 * (r["ticks"][f["used"]][2][0][0] - r["ticks"][f["source"]][0])
            for r in group
            for f in r["frames"][:-1]
        ]
        summary[mode] = dict(
            n=n,
            stable=sum(x["stable"] for x in rows),
            reached=sum(x["reached"] for x in rows),
            old_move=sum(x["old_move"] for x in rows),
            old_resume=sum(x["old_resume"] for x in rows),
            drift_max_mm=round(max(x["drift"] for x in rows), 3),
            drift_p95_mm=percentile([x["drift"] for x in rows]),
            late=sum(v > 0 for v in late),
            ticks=len(late),
            late_max_ms=round(max(0, max(late)), 3),
            frames=len(ages),
            age_median_ms=round(median(ages), 3),
            age_p95_ms=percentile(ages),
            no_refresh=n - len(delays),
            resume_median_ms=round(median(delays), 3) if delays else None,
            resume_p95_ms=percentile(delays) if delays else None,
        )
    return summary


if __name__ == "__main__":
    print(
        json.dumps(
            audit(json.loads(gzip.decompress(Path(sys.argv[1]).read_bytes()))), indent=2
        )
    )
