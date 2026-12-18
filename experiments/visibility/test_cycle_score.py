import unittest

from robot.cycle_score import audit, summarize
from test_push_score import fixture


def sample():
    data = fixture()
    data["rows"][2].update(steps=7)
    data["rows"][2]["observations"].pop()
    data.update(
        batch=2,
        size=192,
        batch_ms=[500, 24, 24, 24],
        cycles=[
            {
                "first": 0,
                "t": t,
                "active": active,
                "ticks": ticks,
                "render_ms": 25,
                "vision_ms": 50,
                "total_ms": total,
            }
            for t, active, ticks, total in [
                (0, 2, 6, 75),
                (6, 2, 6, 900),
                (12, 1, 1, 1000),
            ]
        ],
    )
    return data


class TestCycleScore(unittest.TestCase):
    def reject(self, data):
        with self.assertRaises(ValueError):
            audit(data, 17, 2, 20)

    def test_boundary(self):
        data = sample()
        data["rows"][2]["steps"] = 6
        data["rows"][2]["observations"].pop()
        data["cycles"][1]["active"] = 1
        data["cycles"][0]["vision_ms"] += 0.0000009
        result = audit(data, 17, 2, 20)
        self.assertEqual(result["full_load"]["cycles"], 1)
        self.assertEqual(result["full_load"]["over_75_ms"], 0)
        self.assertEqual(result["complete"]["p95_ms"], 900)

    def test_partial_load(self):
        result = audit(sample(), 17, 2, 20)
        self.assertEqual(result["full_load"]["cycles"], 1)
        self.assertEqual(
            result["complete"],
            {
                "cycles": 2,
                "median_ms": 487.5,
                "max_ms": 900,
                "p95_ms": 900,
                "over_75_ms": 1,
                "render_median_ms": 25,
            },
        )
        self.assertIsNone(summarize([])["median_ms"])
        self.assertEqual(
            summarize([{"render_ms": 1, "total_ms": i} for i in range(1, 21)])[
                "p95_ms"
            ],
            19,
        )

    def test_missing_and_duplicate(self):
        data = sample()
        data["cycles"].pop()
        self.reject(data)
        data["cycles"].append(data["cycles"][0])
        self.reject(data)

    def test_nested_renderer(self):
        for timings in ([1, 2, 3], [100, 26, 24, 24], [float("nan"), 1, 1, 1]):
            data = sample()
            data["batch_ms"] = timings
            self.reject(data)
        data = sample()
        data["cycles"].reverse()
        self.reject(data)

    def test_tampering(self):
        for name, val in (
            ("ticks", 6),
            ("active", 2),
            ("t", True),
            ("first", 1),
            ("render_ms", 0),
            ("vision_ms", float("inf")),
            ("total_ms", float("nan")),
            ("total_ms", 74.999998),
        ):
            data = sample()
            data["cycles"][-1][name] = val
            self.reject(data)
        data = sample()
        data["rows"][0]["success"] = True
        self.reject(data)


class TestCycleComparison(unittest.TestCase):
    def test_batch_identity(self):
        from robot.compare_cycles import match_trajectories

        first, second = sample(), sample()
        second["rows"].reverse()
        match_trajectories(first, second)
        second["rows"][0]["contacts"] += 1
        with self.assertRaises(ValueError):
            match_trajectories(first, second)
