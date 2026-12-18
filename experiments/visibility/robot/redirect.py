"""Custom moving-goal stress task. This is outside the official MT1 protocol."""

import argparse
import json
from pathlib import Path

import metaworld
import mujoco
import numpy as np
from reach import CAMERAS, SIZE, Controller, calibration, triangulate


def checked_estimate(images, cameras):
    """Reject glints and skew rays. No simulated target state is read."""
    rays = []
    for im, (origin, rotation, focal), minimum in zip(images, cameras, (12, 2)):
        r, g, b = im.transpose(2, 0, 1)
        y, x = np.where((r > 195) & (g < 55) & (b < 55))
        if len(x) < minimum:
            return None
        c = (SIZE - 1) / 2
        ray = rotation @ np.array([np.median(x) - c, c - np.median(y), -focal])
        rays.append(ray / np.linalg.norm(ray))
    normal = np.cross(*rays)
    if abs(normal @ (cameras[0][0] - cameras[1][0])) > 0.012 * np.linalg.norm(normal):
        return None
    return triangulate(images, cameras)


def run(seed, n, checked=False):
    bench = metaworld.MT1("reach-v3", seed=seed)
    env = bench.train_classes["reach-v3"]()
    renderer = mujoco.Renderer(env.model, SIZE, SIZE)
    rows = []
    try:
        goals = []
        for i, task in enumerate(bench.train_tasks):
            env.set_task(task)
            env.reset(seed=seed + i)
            goals.append(env.data.site("goal").xpos.copy())
        rng = np.random.default_rng(seed)
        for i in range(n):
            # Keep disjoint success spheres. The agent never sees these positions.
            pool = np.flatnonzero(
                np.linalg.norm(np.asarray(goals) - goals[i], axis=1) > 0.11
            )
            j = int(rng.choice(pool))
            switch = int(rng.integers(6, 14))
            for policy in (
                ["checked"] if checked else ["initial", "static_filter", "retarget"]
            ):
                env.set_task(bench.train_tasks[i])
                env.reset(seed=seed + i)
                cameras = tuple(calibration(env))
                agent = Controller()
                renders = 0
                success = False
                for t in range(100):
                    if t == switch:
                        env._target_pos = goals[j].copy()
                        env.model.site("goal").pos[:] = goals[j]
                        mujoco.mj_forward(env.model, env.data)
                    images = []
                    if t == 0 or (policy != "initial" and t % 6 == 0):
                        for name in CAMERAS:
                            renderer.update_scene(env.data, camera=name)
                            images.append(renderer.render().copy())
                            renders += 1
                    if policy in ("retarget", "checked") and images:
                        estimate = (checked_estimate if checked else triangulate)(
                            images, cameras
                        )
                        if estimate is not None:
                            agent.target = estimate
                            agent.updates += 1
                        images = []
                    _, _, term, trunc, info = env.step(agent.act(images, cameras))
                    if t >= switch:
                        np.testing.assert_allclose(
                            env.data.site("goal").xpos, goals[j], atol=1e-6
                        )
                        success = bool(info["success"])
                        if success != bool(
                            np.linalg.norm(env.tcp_center - goals[j]) <= 0.05
                        ):
                            raise ValueError("Simulator success mismatch")
                        if success:
                            break
                    if term or trunc:
                        break
                rows.append(
                    dict(
                        i=i,
                        j=j,
                        switch=switch,
                        policy=policy,
                        success=success,
                        steps=t + 1,
                        renders=renders,
                        updates=agent.updates,
                    )
                )
    finally:
        renderer.close()
        env.close()
    counts = {
        p: sum(r["success"] for r in rows if r["policy"] == p)
        for p in sorted({r["policy"] for r in rows})
    }
    return dict(custom=True, seed=seed, episodes_per_policy=n, counts=counts, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=27)
    p.add_argument("--episodes", type=int, default=50, choices=range(1, 51))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checked", action="store_true")
    args = p.parse_args()
    r = run(args.seed, args.episodes, args.checked)
    print(r["counts"])
    args.output.write_text(json.dumps(r, indent=2) + "\n")
