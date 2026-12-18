"""Batched reach-v3 closed loop. Only RGB and static cameras enter the policy."""

import argparse
import hashlib
import json
from time import perf_counter

import metaworld
import mujoco
import numpy as np

from reach import CAMERAS, SIZE, Controller, triangulate
from rtx_bridge import Poses, VisualModel

VIEWS = CAMERAS + ("corner",)
MODES = ("frozen", "stereo", "rescue")


def calibration(env, size=SIZE):
    result = []
    for name in VIEWS:
        spec = env.model.camera(name)
        if spec.bodyid[0] != 0:
            raise ValueError("camera must be fixed")
        pose = env.data.camera(name)
        focal = size / (2 * np.tan(np.deg2rad(spec.fovy[0]) / 2))
        result.append((pose.xpos.copy(), pose.xmat.reshape(3, 3).copy(), focal))
    return tuple(result)


def estimate(frame, cameras, rescue, limits=(12, 2, 2)):
    # Albedo only. The red puck is brighter than the marker.
    pixels = np.rint(np.clip(frame, 0, 1) * 255).astype(np.uint8)
    pixels[pixels[..., 0] > 214] = 0
    rays = []
    for im, (origin, rotation, focal), limit in zip(pixels, cameras, limits):
        r, g, b = im.transpose(2, 0, 1)
        y, x = np.where((r > 195) & (g < 55) & (b < 55))
        if len(x) < limit:
            rays.append(None)
            continue
        c = (im.shape[1] - 1) / 2
        ray = rotation @ np.array([np.median(x) - c, c - np.median(y), -focal])
        rays.append(ray / np.linalg.norm(ray))
    reason = None
    for i, j in [(0, 1), (0, 2), (1, 2)] if rescue else [(0, 1)]:
        if rays[i] is None or rays[j] is None:
            reason = reason or "hidden"
            continue
        normal = np.cross(rays[i], rays[j])
        if abs(normal @ (cameras[i][0] - cameras[j][0])) > 0.012 * np.linalg.norm(
            normal
        ):
            reason = reason or "skew"
            continue
        target = triangulate(pixels[[i, j]], (cameras[i], cameras[j]))
        if target is not None:
            return target, f"{i}{j}"
        reason = reason or "geometry"
    return None, reason


def tasks(bench, env, seed):
    goals = []
    for i, task in enumerate(bench.train_tasks):
        env.set_task(task)
        env.reset(seed=seed + i)
        goals.append(env.data.site("goal").xpos.copy())
    rng = np.random.default_rng(seed)
    schedule = []
    for i, g in enumerate(goals):
        pool = np.flatnonzero(np.linalg.norm(np.array(goals) - g, axis=1) > 0.11)
        j = int(rng.choice(pool))
        schedule.append((i, j, int(rng.integers(6, 14))))
    return goals, schedule


def reset(env, bench, i, seed):
    env.set_task(bench.train_tasks[i])
    env.reset(seed=seed + i)


def advance(env, agent, cameras, goal, switch, t):
    _, _, term, trunc, info = env.step(agent.act([], cameras))
    if t >= switch:
        np.testing.assert_allclose(env.data.site("goal").xpos, goal, atol=1e-6)
        if bool(info["success"]) != bool(np.linalg.norm(env.tcp_center - goal) <= 0.05):
            raise ValueError("inconsistent success")
    return bool(t >= switch and info["success"]), bool(term or trunc)


def render_function(model, chips=1, size=SIZE, *, audit=False):
    import jax
    import tpu_rtx

    if jax.default_backend() != "tpu":
        raise RuntimeError("expected TPU")
    ids = tuple(model.camera(name).id for name in VIEWS)
    scene = tpu_rtx.compile(
        model,
        cam_id=ids,
        res=(size, size),
        outputs=("rgb", "seg_id") if audit else ("rgb",),
        shader="exact_gbuffer",
        sharding=chips,
        use_shadows=False,
        include_meshes=True,
        mesh_backend="bvh",
        dtype="float32",
    )
    if scene.mesh_bvh is None or any(
        model.marker not in s.enabled_geom_ids for s in scene.specs
    ):
        raise RuntimeError("marker or meshes missing")
    times = []

    def render(poses):
        t = perf_counter()
        batch = Poses(*(np.stack(values) for values in zip(*poses)))
        outputs = tpu_rtx.render(jax.device_put(batch) if chips == 1 else batch, scene)
        output = outputs["rgb"]
        if len(output.sharding.device_set) != chips:
            raise RuntimeError("unexpected output placement")
        rgb = np.asarray(output)
        times.append((perf_counter() - t) * 1000)
        if (
            rgb.shape != (len(poses), len(VIEWS), size, size, 3)
            or not np.isfinite(rgb).all()
        ):
            raise ValueError("invalid render")
        if audit:
            ids = np.asarray(outputs["seg_id"])
            if ids.shape != rgb.shape[:-1]:
                raise ValueError("invalid segmentation")
            return rgb, ids
        return rgb

    return render, dict(
        device=jax.devices()[0].device_kind,
        jax=jax.__version__,
        renderer=tpu_rtx.__version__,
        mesh_instances=len(scene.mesh_bvh.mesh_gids),
        batch_ms=times,
    )


def batch_run(envs, bench, model, render, goals, plan, seed, mode, dropout=False):
    agents = [Controller() for _ in envs]
    rows = []
    for env, (i, j, switch) in zip(envs, plan):
        reset(env, bench, i, seed)
        rows.append(
            dict(
                i=i,
                j=j,
                switch=switch,
                policy=mode,
                success=False,
                steps=0,
                observations=[],
                accepted=0,
            )
        )
    cams = calibration(envs[0])
    active = set(range(len(envs)))
    for t in range(100):
        if not active:
            break
        # Apply changes before the observation at a stride boundary.
        for k in active:
            row = rows[k]
            if t == row["switch"]:
                e = envs[k]
                e._target_pos = goals[row["j"]].copy()
                e.model.site("goal").pos[:] = e._target_pos
                mujoco.mj_forward(e.model, e.data)
        if t == 0 or (mode != "frozen" and t % 6 == 0):
            rgb = render([model.snapshot(e.data) for e in envs])
            for k in active:
                row = rows[k]
                pixels = rgb[k]
                if dropout and t >= 6:
                    pixels = pixels.copy()
                    pixels[row["i"] % 2] = 0
                target, why = estimate(pixels, cams, mode == "rescue")
                if target is not None:
                    agents[k].target = target
                    agents[k].updates += 1
                    row["accepted"] += 1
                row["observations"].append(
                    [t, why, hashlib.sha256(pixels.tobytes()).hexdigest()[:16]]
                )
        for k in sorted(active):
            row = rows[k]
            success, done = advance(
                envs[k], agents[k], cams, goals[row["j"]], row["switch"], t
            )
            row.update(steps=t + 1, success=success)
            if success or done:
                active.remove(k)
    return rows


def run(seeds, n, batch, chips=1, dropout=False):
    if batch < 1 or chips < 1 or batch % chips or n % batch or not 1 <= n <= 50:
        raise ValueError("use whole batches of at most 50 tasks")
    bench = metaworld.MT1("reach-v3", seed=seeds[0])
    envs = [bench.train_classes["reach-v3"]() for _ in range(batch)]
    try:
        model = VisualModel(envs[0].model)
        device_render, info = render_function(model, chips)
        if chips > 1:
            baseline, one = render_function(model, 1)
            info["single_ms"] = one["batch_ms"]
            info["max_errors"] = []

        def render(poses):
            rgb = device_render(poses)
            if chips > 1 and len(info["single_ms"]) < 7:
                ref = baseline(poses)
                err = float(np.max(np.abs(ref - rgb)))
                info["max_errors"].append(err)
                if err > 1e-5:
                    raise ValueError(f"sharding drift {err}")
            return rgb

        runs = []
        for seed in seeds:
            bench = metaworld.MT1("reach-v3", seed=seed)
            goals, schedule = tasks(bench, envs[0], seed)
            rows = []
            for start in range(0, n, batch):
                for mode in MODES:
                    rows.extend(
                        batch_run(
                            envs,
                            bench,
                            model,
                            render,
                            goals,
                            schedule[start : start + batch],
                            seed,
                            mode,
                            dropout,
                        )
                    )
                print("completed", seed, start + batch, flush=True)
            counts = {
                m: sum(r["success"] for r in rows if r["policy"] == m) for m in MODES
            }
            runs.append(dict(seed=seed, rows=rows, counts=counts))
            print(seed, counts, flush=True)
        return dict(
            **info,
            runs=runs,
            batch=batch,
            n=n,
            cameras=VIEWS,
            physics="host MuJoCo",
            mujoco=mujoco.__version__,
            custom=True,
            chips=chips,
            dropout=dropout,
        )
    finally:
        for e in envs:
            e.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[27, 905])
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--chips", type=int, default=1)
    parser.add_argument("--dropout", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.seeds, args.episodes, args.batch, args.chips, args.dropout)
        ),
        flush=True,
    )
