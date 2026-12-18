"""Paired RGB-only reach under camera shutters. Geometry diagnostics stay in the scorer."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from realtime import retarget
from rtx_loop import (
    VisualModel,
    calibration,
    estimate,
    render_function,
    tasks,
    reset,
    Controller,
    metaworld,
    mujoco,
    VIEWS,
)

START, MOVE, END, STEPS = 12, 16, 32, 80
MODES = ("cache", "clear")
MASKS = (0, 1, 3)


class Shutters(VisualModel):
    def __init__(self, model):
        super().__init__(model)
        # Render copies only. The original transparent collision shapes stay intact.
        self.geom_group = model.geom_group.copy()
        self.geom_type = model.geom_type.copy()
        self.panels = np.flatnonzero(
            (model.geom_group == 1)
            & (model.geom_rgba[:, 3] == 0)
            & (model.geom_matid == -1)
        )[:2]
        if len(self.panels) != 2:
            raise ValueError("need two hidden visual slots")
        self.geom_type[self.panels] = int(mujoco.mjtGeom.mjGEOM_BOX)
        self.geom_size[self.panels] = [0.085, 0.085, 0.002]
        self.geom_rgba[self.panels] = [0.2, 0.35, 0.42, 1]
        self.geom_group[self.panels] = 0

    def pose(self, data, mask):
        p = self.snapshot(data)
        for i, g in enumerate(self.panels):
            c = self.camera(VIEWS[i]).id
            rot = p.cam_xmat[c]
            p.geom_xmat[g] = rot
            # Lens cover slides clear of the frustum. Independent of target position.
            p.geom_xpos[g] = (
                p.cam_xpos[c]
                - 0.1 * rot[:, 2]
                + (0 if mask & (1 << i) else 0.35) * rot[:, 0]
            )
        return p


def visibility(model, control, actual, mask):
    out = []
    for v, (ref, seen) in enumerate(zip(control, actual)):
        a = ref == model.marker
        b = seen == model.marker
        blocked = bool(mask & (1 << v))
        covered = int((a & (seen == model.panels[v])).sum()) if blocked else 0
        if (
            blocked
            and (covered != a.sum() or b.any() or not np.all(seen == model.panels[v]))
        ) or (not blocked and not np.array_equal(ref, seen)):
            raise ValueError(
                f"bad shutter view {v}, mask {mask}, reference {a.sum()}, visible {b.sum()}, covered {covered}, ids {np.unique(seen)[:10]}"
            )
        out.append([int(a.sum()), int(b.sum()), covered])
    return out


def update(current, detection, t, mode):
    if detection is not None:
        return (t, detection)
    return current if mode == "cache" else (None, None)


def command(agent, current):
    if current[0] is None:
        return np.zeros(4, np.float32)
    agent.target = np.asarray(current[1])
    return agent.act([], (), limit=0.8)


def run(seed, count, size):
    bench = metaworld.MT1("reach-v3", seed=seed)
    envs = [bench.train_classes["reach-v3"]() for _ in range(4)]
    try:
        goals, schedule = tasks(bench, envs[0], seed)
        model = Shutters(envs[0].model)
        render, info = render_function(model, 4, size, audit=True)
        records = []
        for start in range(0, count, 4):
            plan = schedule[start : start + 4]
            for mask in MASKS:
                for mode in MODES:
                    agents = [Controller() for _ in envs]
                    last = [(None, None)] * 4
                    rows = []
                    for e, (i, j, _) in zip(envs, plan):
                        reset(e, bench, i, seed)
                        rows.append(
                            dict(i=i, j=j, mode=mode, mask=mask, frames=[], ticks=[])
                        )
                    cams = calibration(envs[0], size)
                    for t in range(STEPS):
                        if t == MOVE:
                            for e, (_, j, _) in zip(envs, plan):
                                retarget(e, goals[j])
                        if t % 4 == 0:
                            active = mask if START <= t < END else 0
                            poses = [
                                model.pose(e.data, m) for m in (active, 0) for e in envs
                            ]
                            rgb, ids = render(poses)
                            for k, row in enumerate(rows):
                                target, reason = estimate(
                                    rgb[k],
                                    cams,
                                    True,
                                    tuple(
                                        int(np.ceil(x * (size / 192) ** 2))
                                        for x in (12, 2, 2)
                                    ),
                                )
                                d = None if target is None else target.tolist()
                                last[k] = update(last[k], d, t, mode)
                                vis = visibility(model, ids[k + 4], ids[k], active)
                                row["frames"].append(
                                    [
                                        t,
                                        reason,
                                        d,
                                        vis,
                                        hashlib.sha256(rgb[k].tobytes()).hexdigest(),
                                    ]
                                )
                        for k, (row, e) in enumerate(zip(rows, envs)):
                            a = command(agents[k], last[k])
                            _, _, term, trunc, diag = e.step(a)
                            if term or trunc:
                                raise ValueError("unexpected termination")
                            row["ticks"].append(
                                [
                                    last[k][0],
                                    a.tolist(),
                                    e.tcp_center.tolist(),
                                    bool(diag["success"]),
                                ]
                            )
                    records.extend(rows)
            print(start + 4, flush=True)
        return dict(seed=seed, count=count, size=size, info=info, records=records)
    finally:
        for e in envs:
            e.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("count", type=int, choices=range(4, 49, 4))
    p.add_argument("size", type=int, choices=[128, 192])
    args = p.parse_args()
    data = run(args.seed, args.count, args.size)
    args.output.write_bytes(
        gzip.compress(
            json.dumps(data, allow_nan=False, separators=(",", ":")).encode(), mtime=0
        )
    )
