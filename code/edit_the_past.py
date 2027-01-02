"""A strategy game world where you can change the past, in miniature.
My own toy version of the idea, not the real game's engine.
Plain Python. Run: python edit_the_past.py"""

WINDOW = 60        # how many ticks of the past can still be changed
GAP = 7            # a new time wave starts every GAP ticks
SPEED = 4          # and a wave moves 4 ticks for every tick of play


class World:
    def __init__(self, gap=GAP, speed=SPEED, window=WINDOW):
        self.gap, self.speed, self.window = gap, speed, window
        self.now = 0
        self.orders = {}            # tick -> order. Orders can be edited later
        self.arrivals = {}          # tick -> (tanks that came out of the portal, attack?)
        self.past = [(True, ())]    # one state per tick: (factory stands, names of the tanks)
        self.waves = []             # where each time wave is right now

    def edge(self):
        return max(0, self.now - self.window)

    def order(self, tick, *what):
        assert tick > self.edge(), "too late: that moment is fixed for ever"
        self.orders[tick] = what

    def step(self, t):
        """Work out tick t from tick t-1, the orders, and whoever arrives from the future."""
        factory, tanks = self.past[t - 1]
        came, attack = self.arrivals.get(t, ((), False))
        tanks = tanks + came
        if came and attack:
            factory = False
        order = self.orders.get(t, ("wait",))
        if order[0] == "build" and factory:
            tanks += (order[1],)
        if order[0] == "jump":
            name, to, attack = order[1:]
            going = tuple(x for x in tanks if x == name or name == "anyone")[:1]
            tanks = tuple(x for x in tanks if x not in going)
            if to > self.edge():                        # only the open past can change
                self.arrivals[to] = (tuple(x + "'" for x in going), attack)
        return factory, tanks

    def tick(self):
        self.now += 1
        self.past.append(self.step(self.now))
        if self.now % self.gap == 0:
            self.waves.append(self.edge())
        for i, w in enumerate(self.waves):
            for t in range(w + 1, min(w + self.speed, self.now) + 1):
                if t > self.edge():
                    self.past[t] = self.step(t)
            self.waves[i] = w + self.speed
        self.waves = [w for w in self.waves if w < self.now]


def picture(w, upto=36):
    return " ".join(("F" if f else ".") + str(len(n)) for f, n in w.past[:upto + 1:4])


def paradox(gap=GAP, who="A", show=0):
    """Tank A goes back from tick 30 to tick 5 and destroys the factory that builds it at 10."""
    w = World(gap)
    w.order(10, "build", "A")
    w.order(30, "jump", who, 5, True)
    flips, last = 0, True
    while w.edge() < 45:
        w.tick()
        alive = w.past[20][0] if w.now >= 20 else True
        if alive != last:
            flips += 1
            if flips <= show:
                print(f"  now {w.now:3d}   {picture(w)}")
        last = alive
    return w, flips


def clone():
    w = World()
    w.order(10, "build", "A")
    w.order(30, "jump", "A", 15, False)
    while w.edge() < 16:
        w.tick()
    print("  before:", [len(w.past[t][1]) for t in (12, 20, 35)], "tanks at ticks 12, 20 and 35")
    w.order(30, "wait")                                 # "actually, don't go"
    for _ in range(12):
        w.tick()
    print("  after: ", [len(w.past[t][1]) for t in (12, 20, 35)], w.past[35][1])


if __name__ == "__main__":
    print("The paradox. F = factory stands, number = tanks, one pair every 4 ticks")
    w, flips = paradox(show=4)
    print(f"  {flips} flips in all. The end: {picture(w)}")
    print("\nWho wins if only the gap between waves changes?")
    for gap in range(4, 16):
        w, flips = paradox(gap)
        print(f"  gap {gap:2d}: {flips:2d} flips, factory {'stands' if w.past[20][0] else 'destroyed'}, tanks now: {len(w.past[-1][1])}")
    print("\nSame story, but any tank may take the trip")
    w, flips = paradox(who="anyone")
    print(f"  {flips} flip. The end: {picture(w)}   last tank's name: {w.past[8][1]}")
    print("\nA free tank")
    clone()
