import json
from pathlib import Path
import unittest
from robot.rtx_score import audit

ROOT = Path(__file__).parent / "robot"


class RTXAudit(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((ROOT / "rtx_loop.json").read_text())
        self.ref = json.loads((ROOT / "checked.json").read_text())

    def test_device_evidence(self):
        result = audit(self.data, self.ref)
        self.assertEqual(result["batches"], 153)

    def test_corrupt_run(self):
        for corruption in [
            "replayed",
            "truncated",
            "forged",
            "camera",
            "timing",
            "missing_seed",
        ]:
            with self.subTest(corruption=corruption):
                self.setUp()
                run = self.data["runs"][0]
                row = next(r for r in run["rows"] if r["policy"] == "stereo")
                if corruption == "replayed":
                    for x in row["observations"]:
                        x[2] = row["observations"][0][2]
                elif corruption == "truncated":
                    run["rows"].pop()
                elif corruption == "forged":
                    run["counts"]["frozen"] = 50
                elif corruption == "camera":
                    self.data["dropout"] = True
                elif corruption == "timing":
                    self.data["batch_ms"][1] = float("nan")
                else:
                    self.data["runs"].pop()
                with self.assertRaises(ValueError):
                    audit(self.data, self.ref)

    def test_dropout_device_evidence(self):
        data = json.loads((ROOT / "rtx_dropout.json").read_text())
        self.assertEqual(audit(data, self.ref)["batches"], 203)
        data["max_errors"][2] = 0.01
        with self.assertRaises(ValueError):
            audit(data, self.ref)
