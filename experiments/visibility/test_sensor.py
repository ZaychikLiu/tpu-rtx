"""Fail closed on inconsistent clock evidence and exercise packet failure modes."""

from pathlib import Path
from unittest import TestCase
from robot.sensor import CameraGate, transport
from robot.sensor_score import evaluate, load


class Packets(TestCase):
    def test_replay(self):
        pkt = ["old", "01", [1, 2, 3]]
        for mode in ("ledger", "expire", "cache"):
            gate = CameraGate(mode)
            gate.deliver(4, 0, pkt)
            gate.pause(22, True)
            gate.pause(30, False)
            gate.deliver(36, 32, pkt)
            self.assertEqual(gate.at(36)[0], None if mode == "ledger" else 32)
            gate.deliver(40, 37, ["new", "01", [2, 1, 3]])
            self.assertEqual(gate.at(47)[0], 37)
            self.assertEqual(gate.at(48)[0], 37 if mode == "cache" else None)
            gate.deliver(50, 48, ["black", "hidden", None])
            self.assertEqual(gate.at(50)[0], 37 if mode == "cache" else None)

    def test_transport(self):
        frames = [dict(source=s, result=[[s]]) for s in (0, 7, 14, 21, 28, 35, 42)]
        self.assertEqual(transport(frames, 0, "lag", 32, None), [28, 28, [28]])
        self.assertEqual(transport(frames, 0, "replay", 32, None), [0, 42, [0]])
        self.assertEqual(transport(frames, 0, "black", 32, None), [42, 42, None])
        self.assertEqual(transport(frames, 0, "clean", 32, None), [42, 42, [42]])

    def test_identical_valid_image(self):
        g = CameraGate("ledger")
        p = ["same", "01", [1, 2, 3]]
        g.deliver(3, 0, p)
        g.pause(7, True)
        g.pause(15, False)
        g.deliver(20, 17, p)
        self.assertEqual(g.at(20), (None, None))


class Audit(TestCase):
    @classmethod
    def setUpClass(cls):
        data = load(Path(__file__).parent / "robot/sensor128.json.gz")
        cls.trace = next(
            r
            for r in data["records"]
            if r["fault"] == "replay" and r["mode"] == "cache"
        )

    def test_provenance(self):
        from copy import deepcopy

        self.assertTrue(any(row["stale"] for row in evaluate(self.trace, 128)))
        for i in (0, 1, 2):
            r = deepcopy(self.trace)
            p = next(p for f in r["frames"][:-1] for p in f["delivery"] if p[0] != p[1])
            p[i] = p[1] if i == 0 else p[0] if i == 1 else []
            with self.assertRaises(ValueError):
                list(evaluate(r, 128))

    def test_tamper(self):
        from copy import deepcopy

        for i in (1, 2):
            r = deepcopy(self.trace)
            lane = next(l for t in r["ticks"] for l in t[2] if l[1] is not None)
            lane[i] = None if i == 1 else [42] * 4
            with self.assertRaises(ValueError):
                list(evaluate(r, 128))

    def test_physical_hit_without_recent_vision(self):
        data = load(Path(__file__).parent / "robot/sensor192.json.gz")
        rows = [
            row
            for r in data["records"]
            if r["mode"] == "cache" and r["fault"] == "clean"
            for row in evaluate(r, 192)
        ]
        self.assertEqual(sum(r["physical"] for r in rows), 36)
        self.assertEqual(sum(r["tracked"] for r in rows), 0)

    def test_replay_protection(self):
        data = load(Path(__file__).parent / "robot/sensor128.json.gz")
        for mode, stale in (("cache", 768), ("expire", 764), ("ledger", 0)):
            rows = [
                row
                for r in data["records"]
                if r["mode"] == mode and r["fault"] == "replay"
                for row in evaluate(r, 128)
            ]
            self.assertEqual(len(rows), 48)
            self.assertTrue(all(row["exposed"] for row in rows))
            self.assertEqual(sum(row["stale"] for row in rows), stale)
