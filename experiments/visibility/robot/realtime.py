"""Wall-paced Meta-World reach. One in-flight TPU render, no physics barrier."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter, sleep

import metaworld
import mujoco
import numpy as np
from rtx_loop import (
    Controller,
    VisualModel,
    calibration,
    estimate,
    render_function,
    reset,
    tasks,
)
from sensor import CameraGate, RECOVERY, POLICIES, FAULTS, transport
from timeline import ADAPT, LIMITS, MODES, STEPS, DT, Gate, events


def retarget(e, goal):
    e._target_pos = goal.copy()
    e.model.site("goal").pos[:] = goal
    mujoco.mj_forward(e.model, e.data)


def observe(render, poses, cams, area=False):
    rgb = render(poses)
    out = []
    for frame in rgb:
        limits = (12, 2, 2)
        if area:
            limits = tuple(
                int(np.ceil(x * (frame.shape[1] / 192) ** 2)) for x in limits
            )
        target, reason = estimate(frame, cams, True, limits)
        out.append(
            [
                hashlib.sha256(frame.tobytes()).hexdigest(),
                reason,
                None if target is None else target.tolist(),
            ]
        )
    return perf_counter(), out


def batch(
    envs,
    bench,
    model,
    render,
    goals,
    schedule,
    seed,
    mode,
    worker,
    size=192,
    fault=None,
    blank=None,
):
    agents = [Controller() for _ in envs]
    gates = [CameraGate(mode) if fault else Gate(mode) for _ in envs]
    plans = [events(i, sw) for i, j, sw in schedule]
    for e, (i, j, _) in zip(envs, schedule):
        reset(e, bench, i, seed)
        if abs(e.dt - DT) > 1e-10 or np.linalg.norm(goals[j] - goals[i]) <= 0.11:
            raise ValueError("invalid timing or goal pair")
    cams = calibration(envs[0], size)
    frames = []
    ticks = []
    future = None
    begin = perf_counter()
    for t in range(STEPS):
        deadline = begin + t * DT
        if deadline > perf_counter():
            sleep(max(0, deadline - perf_counter()))
        start = perf_counter()
        for k, (move, stop, resume) in enumerate(plans):
            if t == move:
                retarget(envs[k], goals[schedule[k][1]])
                if fault or mode in LIMITS + ADAPT:
                    gates[k].invalidate(t)
            if t == stop or t == resume:
                gates[k].pause(t, t == stop)
        if future is not None and future.done():
            ready, result = future.result()
            frames[-1].update(ready=ready - begin, used=t, result=result)
            if fault:
                packets = [
                    transport(frames, k, fault, plan[2], blank)
                    for k, plan in enumerate(plans)
                ]
                frames[-1]["delivery"] = packets
                for gate, (_, stamp, packet) in zip(gates, packets):
                    gate.deliver(t, stamp, packet)
            else:
                for gate, (_, _, target) in zip(gates, result):
                    gate.receive(frames[-1]["source"], target)
            future = None
        if future is None:
            poses = [model.snapshot(e.data) for e in envs]
            frames.append(dict(source=t, submit=perf_counter() - begin))
            future = worker.submit(
                observe, render, poses, cams, bool(fault) or mode.startswith("area")
            )
        lanes = []
        for e, agent, gate, (i, j, _), (move, stop, resume) in zip(
            envs, agents, gates, schedule, plans
        ):
            source, target = gate.at(t) if fault else gate.command()
            if target is None:
                action = np.zeros(4, dtype=np.float32)
            else:
                agent.target = np.asarray(target)
                action = agent.act(
                    [],
                    cams,
                    limit=1.0
                    if mode == "resume100" and t >= resume
                    else 0.8
                    if fault
                    else {"cap60": 0.6, "cap40": 0.4, "area80": 0.8}.get(mode, 1.0),
                )
            sent = perf_counter() - begin
            _, _, term, trunc, info = e.step(action)
            goal = goals[j if t >= move else i]
            if term or trunc or np.max(abs(e.data.site("goal").xpos - goal)) > 1e-6:
                raise ValueError("unexpected state")
            hit = bool(info["success"])
            if hit != bool(np.linalg.norm(e.tcp_center - goal) <= 0.05):
                raise ValueError("success mismatch")
            lanes.append([sent, source, action.tolist(), e.tcp_center.tolist(), hit])
        ticks.append([start - begin, perf_counter() - begin, lanes])
    ready, result = future.result()
    frames[-1].update(ready=ready - begin, used=None, result=result)
    record = dict(mode=mode, schedule=schedule, frames=frames, ticks=ticks)
    if fault:
        record["fault"] = fault
    return record


def run(seed, count, size=192, modes=MODES):
    if count % 4 or not 4 <= count <= 48:
        raise ValueError("whole groups of four required")
    bench = metaworld.MT1("reach-v3", seed=seed)
    envs = [bench.train_classes["reach-v3"]() for _ in range(4)]
    try:
        goals, schedule = tasks(bench, envs[0], seed)
        for i, e in enumerate(envs):
            reset(e, bench, i, seed)
        model = VisualModel(envs[0].model)
        render, info = render_function(model, 4, size)
        records = []
        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(
                observe,
                render,
                [model.snapshot(e.data) for e in envs],
                calibration(envs[0], size),
            ).result()
            if modes in (POLICIES, RECOVERY):
                blank = observe(
                    lambda _: np.zeros((1, 3, size, size, 3), np.float32),
                    None,
                    calibration(envs[0], size),
                    True,
                )[1][0]
                for b in range(count // 4):
                    for offset in range(len(FAULTS)):
                        fault = FAULTS[(offset + b) % len(FAULTS)]
                        shift = (b + offset) % len(modes)
                        for mode in modes[shift:] + modes[:shift]:
                            records.append(
                                batch(
                                    envs,
                                    bench,
                                    model,
                                    render,
                                    goals,
                                    schedule[4 * b : 4 * b + 4],
                                    seed,
                                    mode,
                                    worker,
                                    size,
                                    fault,
                                    blank,
                                )
                            )
                return dict(
                    seed=seed,
                    count=count,
                    modes=modes,
                    size=size,
                    info=info,
                    records=records,
                )
            for b in range(count // 4):
                shift = b % len(modes)
                for mode in modes[shift:] + modes[:shift]:
                    records.append(
                        batch(
                            envs,
                            bench,
                            model,
                            render,
                            goals,
                            schedule[4 * b : 4 * b + 4],
                            seed,
                            mode,
                            worker,
                            size,
                        )
                    )
        return dict(
            seed=seed, count=count, modes=modes, size=size, info=info, records=records
        )
    finally:
        for e in envs:
            e.close()


def replay(data):
    seed = data["seed"]
    bench = metaworld.MT1("reach-v3", seed=seed)
    e = bench.train_classes["reach-v3"]()
    goals, schedule = tasks(bench, e, seed)
    worst = 0.0
    try:
        for record in data["records"]:
            for k, (i, j, sw) in enumerate(record["schedule"]):
                if (i, j, sw) != schedule[i]:
                    raise ValueError("schedule drift")
                reset(e, bench, i, seed)
                for t, (_, _, lanes) in enumerate(record["ticks"]):
                    if t == events(i, sw)[0]:
                        retarget(e, goals[j])
                    _, _, action, pos, hit = lanes[k]
                    _, _, term, trunc, info = e.step(np.asarray(action, np.float32))
                    err = float(np.max(abs(e.tcp_center - pos)))
                    if err > 1e-6 or term or trunc or bool(info["success"]) != hit:
                        raise ValueError("replay drift")
                    worst = max(worst, err)
    finally:
        e.close()
    return worst


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=472)
    p.add_argument("--recovery", action="store_true")
    p.add_argument("--sensor", action="store_true")
    p.add_argument("--adapt", action="store_true")
    p.add_argument("--limits", action="store_true")
    p.add_argument("--size", type=int, choices=(96, 128, 192), default=192)
    p.add_argument("--count", type=int, default=48)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    if args.replay:
        print(replay(json.loads(gzip.decompress(args.output.read_bytes()))))
    else:
        data = run(
            args.seed,
            args.count,
            args.size,
            RECOVERY
            if args.recovery
            else POLICIES
            if args.sensor
            else ADAPT
            if args.adapt
            else LIMITS
            if args.limits
            else MODES,
        )
        data["replay_max"] = replay(data)
        args.output.write_bytes(
            gzip.compress(
                json.dumps(data, allow_nan=False, separators=(",", ":")).encode(),
                mtime=0,
            )
        )
        print("replay", data["replay_max"], flush=True)
