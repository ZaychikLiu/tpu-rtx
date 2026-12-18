"""Replay the sensor transport and controller, keeping reported and true age separate."""

from pathlib import Path
import gzip
import hashlib
import json
import sys
import numpy as np

if __package__:
    from .realtime_score import require, validate_clock
    from .timeline import DT, STEPS, events
else:
    from realtime_score import require, validate_clock
    from timeline import DT, STEPS, events

MODES = ("cache", "expire", "ledger")
RECOVERY = ("ledger", "resume100")
FAULTS = ("clean", "black", "lag", "replay")


def evaluate(r, size):
    ticks, frames = r["ticks"], r["frames"]
    mode, fault = r["mode"], r["fault"]
    require(mode in MODES + RECOVERY and fault in FAULTS)
    require(len(ticks) == STEPS and len(r["schedule"]) == 4)
    incoming = validate_clock(ticks, frames)
    recorded = {f["source"]: f["result"] for f in frames}
    require("delivery" not in frames[-1])
    for f in frames[:-1]:
        require(len(f["delivery"]) == 4)
    blank = [hashlib.sha256(bytes(3 * size * size * 3 * 4)).hexdigest(), "hidden", None]
    for k, (i, j, sw) in enumerate(r["schedule"]):
        require(0 <= i < 48 and 0 <= j < 50 and i != j and 6 <= sw < 14)
        move, stop, resume = events(i, sw)
        hand = np.array([0.0, 0.6, 0.155])
        first_seen = {}
        cur = None
        last = []
        stale = overdue = blind = exposed = reject = 0
        refreshed = False
        broken = False
        for t, (_, _, lanes) in enumerate(ticks):
            sent, source, action, pos, hit = lanes[k]
            require(len(pos) == 3 and np.isfinite(pos).all() and type(hit) is bool)
            floor = max(x for x in (0, move, stop, resume) if t >= x)
            if t == floor:
                cur = None
                broken = False
            if t in incoming:
                f = incoming[t]
                capture = stamp = q = f["source"]
                failed = resume <= q < resume + 16
                dark = failed and fault == "black" and q >= resume + 6
                if failed and fault == "lag":
                    capture = stamp = max(x for x in recorded if x <= q - 12)
                if failed and fault == "replay":
                    capture = 0
                packet = blank if dark else recorded[capture][k]
                require(f["delivery"][k] == [capture, stamp, packet])
                exposed += int(dark or capture != q)
                digest, why, target = packet
                if stamp >= floor:
                    broken = target is None
                    duplicate = first_seen.setdefault(digest, stamp) < floor
                    if mode in RECOVERY and duplicate:
                        cur = None
                        reject += int(capture == q and target is not None)
                    elif mode != "cache" and (broken or t - stamp > 10):
                        cur = None
                    elif target is not None:
                        cur = (capture, stamp, target)
            use = cur
            if stop <= t < resume or (cur and mode != "cache" and t - cur[1] > 10):
                use = None
            require(source == (use[1] if use else None))
            cap = 1.0 if mode == "resume100" and t >= resume else 0.8
            v = (
                np.clip(20 * (np.asarray(use[2]) - hand), -cap, cap)
                if use
                else np.zeros(3)
            )
            require(np.array_equal(np.r_[v, 0].astype(np.float32), action))
            hand += 0.01 * v
            if t >= resume:
                moving = any(action)
                stale += int(moving and use[0] < resume)
                overdue += int(moving and t - use[0] > 10)
                blind += int(moving and broken)
                fresh = bool(
                    use and use[0] >= resume + 16 and t - use[0] <= 10 and not broken
                )
                refreshed |= fresh
                last.append((hit, hit and fresh))
        yield dict(
            physical=all(h for h, _ in last[-5:]),
            tracked=all(v for _, v in last[-5:]),
            stale=stale,
            overdue=overdue,
            blind=blind,
            exposed=bool(exposed),
            rejected_clean=reject,
            refresh=refreshed,
        )


def audit(data):
    n = data["count"]
    size = data["size"]
    require(size in (96, 128, 192) and n in range(4, 49, 4))
    modes = tuple(data["modes"])
    mcount = len(modes)
    require(modes in (MODES, RECOVERY) and 0 <= data["replay_max"] <= 1e-6)
    info = data["info"]
    require(
        (info["device"], info["jax"], info["renderer"], info["mesh_instances"])
        == ("TPU v4", "0.10.2", "0.3.0", 12)
    )
    records = data["records"]
    require(
        len(records) == mcount * n
        and len(info["batch_ms"]) == 1 + sum(len(r["frames"]) for r in records)
    )
    require(all(np.isfinite(t) and t > 0 for t in info["batch_ms"]))
    starts = {}
    out = {}
    for idx, r in enumerate(records):
        b, slot = divmod(idx, 4 * mcount)
        offset, m = divmod(slot, mcount)
        key = FAULTS[(offset + b) % 4], modes[(b + offset + m) % mcount]
        require(key == (r["fault"], r["mode"]))
        for k, s in enumerate(r["schedule"]):
            pair = (s, r["frames"][0]["result"][k])
            require(s[0] == 4 * b + k and starts.setdefault(s[0], pair) == pair)
        values = out.setdefault(key, {"late": 0})
        values["late"] += sum(
            end > (t + 1) * DT for t, (_, end, _) in enumerate(r["ticks"])
        )
        for row in evaluate(r, size):
            for field, x in row.items():
                values[field] = values.get(field, 0) + x
    return out


def load(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


if __name__ == "__main__":
    for path in sys.argv[1:]:
        for key, row in sorted(audit(load(path)).items()):
            print(path, *key, *[f"{k}={v}" for k, v in row.items()])
