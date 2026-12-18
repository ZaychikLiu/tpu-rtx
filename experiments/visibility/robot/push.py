"""MT1 push-v3 with three RGB cameras and measured hand position."""

import argparse
from time import perf_counter
import hashlib
import json
import metaworld
import mujoco
import numpy as np

from rtx_loop import SIZE, VIEWS, VisualModel, calibration, render_function

MODES = ("idle", "frozen", "track")


def locate(frame, cameras, goal):
    # Intersect calibrated rays with the horizontal plane of the visible surface.
    points = []
    for k, (rgb, (origin, R, focal)) in enumerate(zip(frame, cameras)):
        r, g, b = rgb.transpose(2, 0, 1)
        mask = (
            ((g > 0.72) & (r < 0.08) & (b < 0.08))
            if goal
            else ((r > 0.9) & (b < 0.08) & (g < 0.08))
        )
        y, x = np.where(mask)
        if x.size < 3:
            continue
        c = (rgb.shape[0] - 1) / 2
        ray = R @ np.array([np.median(x) - c, c - np.median(y), -focal])
        z = 0.04 if k == 0 and not goal else 0.02
        if ray[2] >= 0:
            continue
        point = origin + ray * ((z - origin[2]) / ray[2])
        if abs(point[0]) < 0.25 and 0.43 < point[1] < 1.04:
            points.append(point[:2])
    if not points:
        return None
    return np.median(points, axis=0)


class Pilot:
    def __init__(self, settle=False):
        self.settle = settle
        self.remaining = 0
        self.puck = None
        self.goal = None
        self.phase = 0
        self.updates = 0
        self.retries = 0

    def see(self, image, cams, hand):
        p = locate(image, cams, False)
        if self.goal is None:
            self.goal = locate(image, cams, True)
        if p is not None:
            self.puck = p
            self.updates += 1
            if self.phase == 2 and self.goal is not None:
                delta = self.goal - p
                along = delta / max(np.linalg.norm(delta), 1e-6)
                offset = hand[:2] - p
                # Re-approach after slipping around or past the puck.
                if (
                    offset @ along > 0.008
                    or np.linalg.norm(offset - (offset @ along) * along) > 0.052
                ):
                    self.phase = 0
                    self.retries += 1

    def act(self, hand):
        if self.puck is None or self.goal is None:
            return np.zeros(4)
        if self.settle:
            return self.centered(hand)
        delta = self.goal - self.puck
        behind = self.puck - 0.062 * delta / max(np.linalg.norm(delta), 1e-6)
        if self.phase == 0 and np.linalg.norm(hand[:2] - behind) < 0.009:
            self.phase = 1
        if self.phase == 1 and hand[2] < 0.063:
            self.phase = 2
        xy = behind if self.phase < 2 else self.goal
        z = 0.155 if self.phase == 0 else 0.054
        return np.r_[np.clip(22 * (np.r_[xy, z] - hand), -1, 1), 1.0]

    def centered(self, hand):
        # Let the fingers close before issuing lateral commands.
        if self.phase == 0 and np.linalg.norm(hand[:2] - self.puck) < 0.012:
            self.phase = 1
        if self.phase == 1 and hand[2] < 0.052:
            self.phase = 2
            self.remaining = 10
        xy = self.puck if self.phase < 2 else self.goal
        v = 20 * (np.r_[xy, 0.155 if self.phase == 0 else 0.046] - hand)
        if self.phase == 2 and self.remaining:
            self.remaining -= 1
            v[:2] = 0.0
        elif self.phase == 2:
            v[:2] /= max(1.0, np.linalg.norm(v[:2]))
        return np.r_[np.clip(v, -1, 1), 0.6 if self.phase == 2 else -1.0]


def touched(env):
    obj = env.model.geom("objGeom").id
    fingers = {
        env.model.geom(s).id
        for s in ("rightclaw_it", "rightpad_geom", "leftclaw_it", "leftpad_geom")
    }
    for contact in env.data.contact:
        a, b = map(int, contact.geom)
        if contact.efc_address >= 0 and (
            (a == obj and b in fingers) or (b == obj and a in fingers)
        ):
            return True
    return False


def batch_run(envs, bench, model, render, args, first, mode, cycles):
    rows = []
    agents = [Pilot(args.settle) for _ in envs]
    hands = []
    for k, e in enumerate(envs):
        i = first + k
        e.set_task(bench.train_tasks[i])
        obs, _ = e.reset(seed=args.seed + i)
        # Meta-World can leave the rendered site at a previous height on reuse.
        # This check belongs to the evaluator. No goal coordinates go to Pilot.
        np.testing.assert_allclose(
            e.data.site("goal").xpos, obs[-3:], rtol=0, atol=1e-6
        )
        hands.append(obs[:3].copy())
        rows.append(
            dict(
                i=i,
                policy=mode,
                start=obs[4:7].tolist(),
                goal=obs[-3:].tolist(),
                success=False,
                steps=0,
                contacts=0,
                actions=[],
                observations=[],
            )
        )
    cams = calibration(envs[0], args.size)
    active = set(range(len(envs)))
    for t in range(args.steps):
        if not active:
            break
        if mode != "idle" and (t == 0 or (mode == "track" and t % 6 == 0)):
            start = perf_counter()
            live = len(active)
            images = render([model.snapshot(e.data) for e in envs])
            rendered = perf_counter()
            for k in active:
                rgb = images[k]
                row = rows[k]
                agents[k].see(rgb, cams, hands[k])
                row["observations"].append(
                    [t, hashlib.sha256(rgb.tobytes()).hexdigest()]
                )
                if t == 0:
                    row["initial_estimates"] = [
                        None if p is None else p.tolist()
                        for p in (agents[k].puck, agents[k].goal)
                    ]
            processed = perf_counter()
        for k in sorted(active):
            env = envs[k]
            row = rows[k]
            act = agents[k].act(hands[k]) if mode != "idle" else np.zeros(4)
            act = act.astype(np.float32)
            row["actions"].append(act.tolist())
            # Custom condition only. Apply a lateral force for three control
            # periods, before the hand descends. Never set a simulated pose.
            body = env.model.body("obj").id
            force = (
                (args.force if row["i"] % 2 == 0 else -args.force)
                if 4 <= t < 7
                else 0.0
            )
            env.data.xfrc_applied[body, 0] = force
            try:
                obs, _, term, trunc, info = env.step(act)
            finally:
                env.data.xfrc_applied[body, 0] = 0.0
            if t == 11:
                row["after_impulse"] = obs[4:7].tolist()
            hands[k] = obs[:3].copy()
            row["contacts"] += int(touched(env))
            distance = np.linalg.norm(obs[4:7] - row["goal"])
            if abs(distance - info["obj_to_target"]) > 1e-6 or bool(
                distance <= 0.05
            ) != bool(info["success"]):
                raise RuntimeError("inconsistent simulator result")
            row.update(
                steps=t + 1,
                success=bool(info["success"]),
                final=obs[4:7].tolist(),
                updates=agents[k].updates,
                retries=agents[k].retries,
            )
            if row["success"] or term or trunc:
                active.remove(k)
        if mode == "track" and ((t + 1) % 6 == 0 or not active or t + 1 == args.steps):
            end = perf_counter()
            cycles.append(
                dict(
                    first=first,
                    t=t - t % 6,
                    active=live,
                    ticks=t % 6 + 1,
                    render_ms=1000 * (rendered - start),
                    vision_ms=1000 * (processed - rendered),
                    total_ms=1000 * (end - start),
                )
            )
    return rows


def run(args):
    if not (
        1 <= args.count <= 50
        and 1 <= args.steps <= 500
        and args.batch > 0
        and args.count % args.batch == 0
        and args.batch % args.chips == 0
    ):
        raise ValueError("invalid batch or time budget")
    bench = metaworld.MT1("push-v3", seed=args.seed)
    template = bench.train_classes["push-v3"]()
    try:
        model = VisualModel(template.model)
        render, metadata = render_function(model, args.chips, args.size)
        rows = []
        cycles = []
        for first in range(0, args.count, args.batch):
            for mode in MODES:
                envs = [bench.train_classes["push-v3"]() for _ in range(args.batch)]
                try:
                    rows += batch_run(
                        envs, bench, model, render, args, first, mode, cycles
                    )
                finally:
                    for e in envs:
                        e.close()
            print("completed", first + args.batch, flush=True)
        return dict(
            **metadata,
            **vars(args),
            limit=args.steps,
            rows=rows,
            cycles=cycles,
            cameras=VIEWS,
            physics="host MuJoCo",
            mujoco=mujoco.__version__,
        )
    finally:
        template.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=SIZE, choices=(96, 128, 192))
    p.add_argument("--settle", action="store_true")
    p.add_argument("--force", type=float, choices=(0.0, 28.0), default=0.0)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--chips", type=int, choices=[1, 2, 4], default=4)
    print(json.dumps(run(p.parse_args()), allow_nan=False), flush=True)
