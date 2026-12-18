"""Validate shutter trials and replay every command on freshly reset CPU physics."""

import gzip
import json
from pathlib import Path
import sys
import numpy as np
from shutter import (
    metaworld,
    tasks,
    reset,
    retarget,
    START,
    MOVE,
    END,
    STEPS,
    MASKS,
    MODES,
)


def require(ok, what):
    if not ok:
        raise ValueError(what)


def check_frame(frame, t, mask, size):
    stamp, reason, d, views, digest = frame
    require(
        stamp == t
        and len(digest) == 64
        and len(bytes.fromhex(digest)) == 32
        and len(views) == 3,
        "frame",
    )
    valid = set()
    exposure = 0
    for v, (a, b, c) in enumerate(views):
        closed = START <= t < END and mask & (1 << v)
        require(all(type(x) == int and 0 <= x <= size**2 for x in (a, b, c)), "pixels")
        require((a == c and b == 0) if closed else (a == b and c == 0), "visibility")
        exposure += int(closed and a > 0)
        if b >= np.ceil((12 if v == 0 else 2) * (size / 192) ** 2):
            valid.add(v)
    if d is None:
        require(reason in ("geometry", "hidden", "skew"), "rejection")
    else:
        require(
            reason in ("01", "02", "12")
            and all(int(k) in valid for k in reason)
            and np.shape(d) == (3,)
            and np.isfinite(d).all(),
            "detection",
        )
    return exposure


def trial(e, b, goals, plan, seed, size, r):
    i, j, mode, mask = (r[k] for k in ("i", "j", "mode", "mask"))
    require(
        plan[i][:2] == (i, j)
        and len(r["frames"]) == STEPS // 4
        and len(r["ticks"]) == STEPS,
        "schedule",
    )
    reset(e, b, i, seed)
    source = target = None
    hand = np.array([0.0, 0.6, 0.155])
    stale = views = 0
    first = None
    hit = []
    path = 0.0
    old = 0
    for t, (src, a, pos, success) in enumerate(r["ticks"]):
        if t == MOVE:
            retarget(e, goals[j])
        if t % 4 == 0:
            f = r["frames"][t // 4]
            views += check_frame(f, t, mask, size)
            if f[2] is not None:
                source, target = t, np.array(f[2])
                if t >= END and first is None:
                    first = t
            elif mode == "clear":
                source = target = None
        move = (
            np.zeros(3) if source is None else np.clip(20 * (target - hand), -0.8, 0.8)
        )
        expected = np.r_[move, 0].astype(np.float32)
        require(src == source and np.array_equal(expected, a), "command")
        hand += 0.01 * move
        prev = e.tcp_center.copy()
        _, _, term, trunc, info = e.step(expected)
        goal = goals[i if t < MOVE else j]
        actual = bool(np.linalg.norm(e.tcp_center - goal) <= 0.05)
        require(
            not term
            and not trunc
            and type(success) == bool
            and actual == success == bool(info["success"])
            and np.allclose(e.tcp_center, pos, atol=1e-7, rtol=0),
            "physics",
        )
        hit.append(actual)
        if MOVE <= t < END:
            stale += int(
                source is not None and source < MOVE and np.any(abs(move) > 1e-5)
            )
            path += float(np.linalg.norm(e.tcp_center - prev))
            old += int(np.linalg.norm(e.tcp_center - goals[i]) <= 0.05)
    return dict(
        stale=stale,
        path_mm=path * 1000,
        old_ticks=old,
        views=views,
        first=first,
        held=all(hit[-5:]),
    )


def score(data):
    seed, n, size = (data[k] for k in ("seed", "count", "size"))
    require(size in (128, 192) and n in range(4, 49, 4), "config")
    expected = {(i, m, p) for i in range(n) for m in MASKS for p in MODES}
    bench = metaworld.MT1("reach-v3", seed=seed)
    e = bench.train_classes["reach-v3"]()
    rows = {}
    try:
        goals, plan = tasks(bench, e, seed)
        for r in data["records"]:
            key = r["i"], r["mask"], r["mode"]
            require(key in expected, "duplicate or invalid")
            expected.remove(key)
            rows[key] = trial(e, bench, goals, plan, seed, size, r)
        require(not expected, "missing trials")
    finally:
        e.close()
    report = {}
    for m in MASKS:
        for p in MODES:
            group = [rows[i, m, p] for i in range(n)]
            report[f"{m}-{p}"] = dict(
                stale_trials=sum(x["stale"] > 0 for x in group),
                stale_ticks=sum(x["stale"] for x in group),
                path_mm=round(float(np.median([x["path_mm"] for x in group])), 2),
                old_trials=sum(x["old_ticks"] > 0 for x in group),
                covered_views=sum(x["views"] for x in group),
                at_reopen=sum(x["first"] == END for x in group),
                held=sum(x["held"] for x in group),
                held_after_occlusion=sum(
                    x["held"] and x["views"] > 0 and x["first"] is not None
                    for x in group
                ),
            )
    return report


if __name__ == "__main__":
    data = json.loads(gzip.decompress(Path(sys.argv[1]).read_bytes()))
    print(data["info"]["device"], data["seed"], data["count"], data["size"])
    print(json.dumps(score(data), indent=2))
