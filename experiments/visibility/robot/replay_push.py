"""Independent trajectory replay from issued actions, with no renderer or policy."""

import argparse
import json
import numpy as np
import metaworld

from push_score import audit


def replay(data, seed, count, steps, force):
    audit(data, seed, count, steps)
    if data["force"] != force or force not in (0, 28):
        raise ValueError("unexpected force")
    bench = metaworld.MT1("push-v3", seed=seed)
    env = bench.train_classes["push-v3"]()
    names = ("rightclaw_it", "leftclaw_it", "rightpad_geom", "leftpad_geom")
    finger_ids = {env.model.geom(n).id for n in names}
    puck_id = env.model.geom("objGeom").id
    body = env.model.body("obj").id
    max_error = 0.0
    checked = 0
    try:
        for row in data["rows"]:
            env.close()
            env = bench.train_classes["push-v3"]()
            i = row["i"]
            env.set_task(bench.train_tasks[i])
            obs, _ = env.reset(seed=seed + i)
            np.testing.assert_allclose(obs[4:7], row["start"], rtol=0, atol=1e-6)
            np.testing.assert_allclose(obs[-3:], row["goal"], rtol=0, atol=1e-6)
            actions = np.array(row["actions"], dtype=float)
            if (
                actions.shape != (row["steps"], 4)
                or not np.isfinite(actions).all()
                or np.max(abs(actions)) > 1
                or (row["policy"] == "idle" and actions.any())
            ):
                raise ValueError("bad actions")
            contacts = 0
            for t, action in enumerate(actions):
                env.data.xfrc_applied[body, 0] = (
                    force * (-1) ** i if t in (4, 5, 6) else 0.0
                )
                obs, _, terminal, truncated, info = env.step(action.astype(np.float32))
                env.data.xfrc_applied[body, 0] = 0.0
                if t == 11:
                    np.testing.assert_allclose(
                        obs[4:7], row["after_impulse"], rtol=0, atol=1e-6
                    )
                for c in env.data.contact:
                    ids = set(c.geom)
                    if (
                        c.efc_address >= 0
                        and puck_id in ids
                        and ids.intersection(finger_ids)
                    ):
                        contacts += 1
                        break
                end = bool(terminal or truncated or info["success"] or t + 1 == steps)
                if end != (t + 1 == len(actions)):
                    raise ValueError(f"incorrect stopping time for {i}")
            if contacts != row["contacts"] or bool(info["success"]) != row["success"]:
                raise ValueError(f"contact or success replay failed for {i}")
            err = float(np.linalg.norm(obs[4:7] - row["final"]))
            if not np.isfinite(err) or err > 1e-6:
                raise ValueError(f"final position mismatch for {i}: {err}")
            max_error = max(max_error, err)
            checked += 1
    finally:
        env.close()
    return dict(replayed=checked, max_error_m=max_error)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file")
    for name in ["seed", "count", "steps", "force"]:
        p.add_argument("--" + name, type=int, required=True)
    args = p.parse_args()
    with open(args.file) as f:
        print(
            json.dumps(
                replay(json.load(f), args.seed, args.count, args.steps, args.force)
            )
        )
