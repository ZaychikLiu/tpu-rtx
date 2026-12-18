import unittest
from copy import deepcopy

from robot.push_score import POLICIES, audit


def fixture():
    rows = []
    for i in range(2):
        for p in POLICIES:
            ticks = {"idle": [], "frozen": [0], "track": [0, 6, 12]}[p]
            success = p == "track" or (p == "frozen" and i == 1)
            rows.append(
                {
                    "i": i,
                    "policy": p,
                    "start": [0.14, 0, 0],
                    "goal": [0, 0, 0],
                    "final": [0, 0, 0.05 if success else 0.15],
                    "steps": 13,
                    "contacts": 3 if p == "track" else 0,
                    "success": success,
                    "observations": [[t, f"{i + t:064x}"] for t in ticks],
                }
            )
    return {
        "seed": 17,
        "count": 2,
        "limit": 20,
        "device": "test",
        "renderer": "stub",
        "rows": rows,
    }


class TestPushScore(unittest.TestCase):
    def reject(self, data):
        with self.assertRaises(ValueError):
            audit(data, 17, 2, 20)

    def test_report(self):
        data = fixture()
        data["rows"].reverse()
        data["rows"][0]["start"][1] = 1e-6
        report = audit(data, 17, 2, 20)
        self.assertEqual(report["track"]["contact_successes"], 2)
        self.assertEqual(report["frozen"]["contact_episodes"], 0)
        self.assertEqual(report["frozen"]["success_without_contact"], [1])
        self.assertEqual(report["frozen"]["successes"], 1)
        self.assertAlmostEqual(report["frozen"]["median_final_distance_m"], 0.1)

    def test_schedule(self):
        for key, value in (
            ("seed", 16),
            ("count", 3),
            ("limit", 20.0),
            ("renderer", ""),
            ("device", None),
        ):
            data = fixture()
            data[key] = value
            self.reject(data)
        data = fixture()
        data["rows"].pop()
        self.reject(data)
        data["rows"].append(deepcopy(data["rows"][0]))
        self.reject(data)

    def test_bad_row(self):
        for key, value in (
            ("i", False),
            ("policy", "other"),
            ("contacts", 14),
            ("contacts", -1),
            ("steps", 0),
            ("steps", 21),
            ("success", 1),
            ("success", False),
            ("final", [0, 0, 0.05001]),
            ("final", [0, 0]),
            ("start", [0.14, 0, 0.000002]),
            ("goal", [0, 0, True]),
            ("final", [float("inf"), 0, 0]),
            ("goal", [0, float("nan"), 0]),
        ):
            data = fixture()
            data["rows"][2][key] = value
            self.reject(data)

    def test_too_close(self):
        data = fixture()
        for row in data["rows"]:
            row["start"][0] = 0.139
        self.reject(data)

    def test_observations(self):
        for idx, val in (
            (0, [[0, "a" * 64]]),
            (1, []),
            (1, [[0, "a" * 64]]),
            (2, [[0, "0" * 64], [6, "a" * 64]]),
        ):
            data = fixture()
            data["rows"][idx]["observations"] = val
            self.reject(data)
        for bad in ([5, "b" * 64], [6, "b" * 63], [6, "G" * 64], [6.0, "a" * 64]):
            data = fixture()
            data["rows"][2]["observations"][1] = bad
            self.reject(data)


class PublishedRuns(unittest.TestCase):
    def test_unpaired_rejected(self):
        import json
        from pathlib import Path

        root = Path(__file__).parent / "robot"
        with self.assertRaisesRegex(ValueError, "different initial images"):
            audit(json.loads((root / "push_unpaired.json").read_text()), 17, 12, 100)

    def test_matching_experiments(self):
        from pathlib import Path
        from robot.paired_push import compare

        report = compare(Path(__file__).parent / "robot", 905, 50, 100)
        self.assertEqual(len(report), 4)
        for run in report.values():
            for trial in run["report"].values():
                self.assertEqual(trial["success_without_contact"], [])
        self.assertEqual(report["centered_28"]["report"]["track"]["successes"], 43)
