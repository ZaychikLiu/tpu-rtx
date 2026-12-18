"""Control events passed to an RGB agent independently of the render worker."""

MODES = ("hold", "epoch", "notify")
LIMITS = ("notify", "cap60", "cap40")
ADAPT = ("notify", "area", "area80")
STEPS = 80
DT = 0.0125


def events(i, sw):
    move = sw + 6
    stop = move + 10 + i % 4
    return move, stop, stop + 8


class Gate:
    def __init__(self, mode):
        self.mode = mode
        self.floor = 0
        self.stopped = False
        self.current = (None, None)

    def invalidate(self, t):
        self.floor = t
        self.current = (None, None)

    def pause(self, t, paused):
        self.stopped = paused
        if self.mode != "hold":
            self.invalidate(t)

    def receive(self, source, target):
        if source >= self.floor and target is not None:
            self.current = source, target

    def command(self):
        return (None, None) if self.stopped else self.current
