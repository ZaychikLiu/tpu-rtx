"""Audit the released blocks against their expected settings and task pairs."""

from pathlib import Path
import gzip
import json
from realtime_score import audit
from timeline import MODES, LIMITS, ADAPT

RUNS = {
    "wall192": (472, 192, MODES),
    "wall128": (472, 128, MODES),
    "wall_limits": (472, 128, LIMITS),
    "wall_area": (821, 128, ADAPT),
    "wall_retest": (472, 128, ADAPT),
}


def check(folder):
    starts = {}
    tasks = {}
    for name, (seed, size, modes) in RUNS.items():
        data = json.loads(gzip.decompress((folder / (name + ".json.gz")).read_bytes()))
        info = data["info"]
        if (data["seed"], data.get("size", 192), tuple(data.get("modes", MODES))) != (
            seed,
            size,
            modes,
        ) or data["count"] != 48:
            raise ValueError("run settings")
        if (info["device"], info["jax"], info["renderer"], info["mesh_instances"]) != (
            "TPU v4",
            "0.10.2",
            "0.3.0",
            12,
        ):
            raise ValueError("renderer mismatch")
        summary = audit(data)
        for r in data["records"]:
            for task, result in zip(r["schedule"], r["frames"][0]["result"]):
                key = (seed, task[0])
                if (
                    tasks.setdefault(key, task) != task
                    or starts.setdefault((key, size), result[0]) != result[0]
                ):
                    raise ValueError("task or first image mismatch")
        print(name, json.dumps(summary))


if __name__ == "__main__":
    check(Path(__file__).parent)
