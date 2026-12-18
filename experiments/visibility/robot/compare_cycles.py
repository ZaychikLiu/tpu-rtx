"""Check that resolution sweeps compare the same physical inputs."""

import json
from pathlib import Path

if __package__:
    from . import cycle_score, push_score
else:
    import cycle_score, push_score


def compare(folder, name, seed, count, sizes, width=4):
    tasks, idle, results = {}, {}, {}
    for size in sizes:
        d = json.loads((folder / f"cycle_{name}_{size}.json").read_text())
        timing = cycle_score.audit(d, seed, count, 100)
        scores = push_score.audit(d, seed, count, 100)
        if (
            d["size"],
            d["chips"],
            d["batch"],
            d["force"],
            d["device"],
            d["cameras"],
        ) != (size, width, width, 28, "TPU v4", ["topview", "corner2", "corner"]) or d[
            "settle"
        ] is not True:
            raise ValueError("unexpected configuration")
        commands = {}
        for r in d["rows"]:
            i = r["i"]
            pair = r["start"], r["goal"]
            if tasks.setdefault(i, pair) != pair:
                raise ValueError("different tasks")
            a = r["actions"]
            if len(a) != r["steps"] or any(
                len(v) != 4
                or any(type(c) not in (int, float) or not -1 <= c <= 1 for c in v)
                for v in a
            ):
                raise ValueError("bad controls")
            if r["policy"] == "idle":
                if (
                    any(any(v) for v in a)
                    or idle.setdefault(i, r["after_impulse"]) != r["after_impulse"]
                ):
                    raise ValueError("changed idle baseline")
            elif commands.setdefault(i, a[:6]) != a[:6]:
                raise ValueError("mismatched initial commands")
        results[size] = dict(
            success={k: v["successes"] for k, v in scores.items()},
            no_contact=scores["track"]["success_without_contact"],
            **timing,
        )
    return results


def match_trajectories(batched, single):
    def table(d):
        return {(r["policy"], r["i"]): r for r in d["rows"]}

    if table(batched) != table(single):
        raise ValueError("trajectory change under single-chip execution")


def evaluate(folder):
    dev = compare(folder, "dev", 17, 12, (192, 128, 96))
    sweep = compare(folder, "sweep", 391, 48, (96, 128, 192))
    single = compare(folder, "single", 391, 48, (192,), width=1)
    match_trajectories(
        *(
            json.loads((folder / f"cycle_{name}_192.json").read_text())
            for name in ("sweep", "single")
        )
    )
    return dict(dev=dev, sweep=sweep, single=single)


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(__file__).parent), indent=2))
