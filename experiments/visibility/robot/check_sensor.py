"""Audit released workloads against prior runs at the same resolution and seed."""

from pathlib import Path
from sensor_score import load, audit, require, MODES, RECOVERY
from collections import Counter


def starts(data):
    return {
        s[0]: (s, result)
        for r in data["records"]
        for s, result in zip(r["schedule"], r["frames"][0]["result"])
    }


def check(folder):
    baseline = starts(load(folder / "wall128.json.gz"))
    for prefix, size in (
        ("sensor", 128),
        ("sensor", 192),
        ("recover", 96),
        ("recover", 128),
    ):
        block = load(folder / f"{prefix}{size}.json.gz")
        require(tuple(block["modes"]) == (MODES if prefix == "sensor" else RECOVERY))
        require((block["count"], block["size"], block["seed"]) == (48, size, 472))
        result = audit(block)
        initial = starts(block)
        require(
            {k: v[0] for k, v in initial.items()}
            == {k: v[0] for k, v in baseline.items()}
        )
        if size != 96:
            require(initial == starts(load(folder / f"wall{size}.json.gz")))
        print(
            prefix,
            size,
            Counter(
                f["used"] - f["source"]
                for r in block["records"]
                for f in r["frames"][:-1]
            ),
        )
        for (fault, mode), v in sorted(result.items()):
            print(
                fault,
                mode,
                *(
                    v[k]
                    for k in (
                        "exposed",
                        "physical",
                        "tracked",
                        "refresh",
                        "stale",
                        "overdue",
                        "blind",
                        "rejected_clean",
                        "late",
                    )
                ),
            )


if __name__ == "__main__":
    check(Path(__file__).parent)
