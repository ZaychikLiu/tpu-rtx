import gzip
import json
from pathlib import Path
import unittest

from robot.timeline import Gate, events
from robot.realtime_score import analyze


class RealtimeTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).parent / "robot" / "wall192.json.gz"
        data = json.loads(gzip.decompress(path.read_bytes()))
        self.trace = next(x for x in data["records"] if x["mode"] == "notify")
        i, _, sw = self.trace["schedule"][0]
        self.move, self.stop, self.resume = events(i, sw)

    def test_resume(self):
        g = Gate("epoch")
        g.receive(0, [1])
        g.pause(8, True)
        g.receive(9, [2])
        self.assertEqual(g.command(), (None, None))
        g.pause(16, False)
        g.receive(15, [3])
        self.assertEqual(g.command(), (None, None))
        g.receive(16, [4])
        self.assertEqual(g.command(), (16, [4]))

    def test_stale_at_resume(self):
        self.trace["ticks"][self.resume][2][0][1] = self.resume - 1
        with self.assertRaises(ValueError):
            analyze(self.trace)

    def test_action_while_stopped(self):
        self.trace["ticks"][self.stop][2][0][2][0] = 1e-7
        with self.assertRaises(ValueError):
            analyze(self.trace)

    def test_trace(self):
        rows = analyze(self.trace)
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(x["old_resume"] == x["old_move"] == 0 for x in rows))
        self.trace["frames"][0]["ready"] = 10
        with self.assertRaises(ValueError):
            analyze(self.trace)

    def test_fake_clock(self):
        self.trace["ticks"][55][0] = 0.0
        with self.assertRaises(ValueError):
            analyze(self.trace)
