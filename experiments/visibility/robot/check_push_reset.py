"""Compare site positions on fresh and reused environments after a push."""

import json
import metaworld
import numpy as np
from push import Pilot


def check():
    bench = metaworld.MT1("push-v3", seed=17)
    errors = []
    for i in range(12):
        e = bench.train_classes["push-v3"]()
        try:
            heights = []
            for mode in ("fresh", "after_idle", "after_push"):
                e.set_task(bench.train_tasks[i])
                obs, _ = e.reset(seed=17 + i)
                heights.append(float(e.data.site("goal").xpos[2] - obs[-1]))
                if mode == "after_push":
                    break
                # Privileged coordinates here only generate a reset diagnostic.
                a = Pilot()
                a.puck, a.goal = obs[4:6].copy(), obs[-3:-1].copy()
                for _ in range(100):
                    act = a.act(obs[:3]) if mode == "after_idle" else np.zeros(4)
                    obs, _, term, trunc, info = e.step(act)
                    if term or trunc or info["success"]:
                        break
            errors.append(heights)
        finally:
            e.close()
    return dict(
        columns=["fresh", "after_idle", "after_push"], site_minus_target_z_m=errors
    )


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
