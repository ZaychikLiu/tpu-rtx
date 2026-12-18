"""Sensor packet transport. Only the scorer may inspect the true capture tick."""

if __package__:
    from .timeline import Gate
else:
    from timeline import Gate

RECOVERY = ("ledger", "resume100")
POLICIES = ("cache", "expire", "ledger")
FAULTS = ("clean", "black", "lag", "replay")
MAX_AGE = 10


class CameraGate(Gate):
    def __init__(self, mode):
        super().__init__(mode)
        self.seen = {}

    def deliver(self, t, stamp, packet):
        digest, _, target = packet
        if stamp < self.floor:
            return
        if self.mode in RECOVERY and self.seen.setdefault(digest, stamp) < self.floor:
            self.current = (None, None)
            return
        if self.mode != "cache" and (target is None or t - stamp > MAX_AGE):
            self.current = (None, None)
            return
        self.receive(stamp, target)

    def at(self, t):
        stamp, target = self.command()
        if self.mode != "cache" and stamp is not None and t - stamp > MAX_AGE:
            return None, None
        return stamp, target


def transport(frames, k, fault, resume, blank):
    frame = frames[-1]
    tick = frame["source"]
    if resume <= tick < resume + 16:
        if fault == "black" and tick >= resume + 6:
            return [tick, tick, blank]
        if fault == "lag":
            frame = next(f for f in reversed(frames) if f["source"] <= tick - 12)
        if fault == "replay":
            frame = frames[0]
    stamp = tick if fault == "replay" else frame["source"]
    return [frame["source"], stamp, frame["result"][k]]
