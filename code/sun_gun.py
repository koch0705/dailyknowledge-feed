"""A solar gun for a phone game: turn a light sensor's reading into charge. Plain Python.

Compares three ways to do it, in places a player might really sit, then catches a lamp.
Run: python sun_gun.py [seed]
"""
import math
import random
import sys

# Typical light in lux, rounded. These are ordinary textbook figures, not measurements of mine.
PLACES = [("dark room", 5), ("living room, evening", 100), ("bright office", 500),
          ("beside a window", 2000), ("cloudy day outside", 10000), ("shade on a sunny day", 20000),
          ("full sun", 100000)]


def straight(lux):
    """Charge in proportion to the light."""
    return min(1, lux / 100000)


def by_tens(lux):
    """Every 10 times more light is one equal step: 10 lux gives 0, 100000 gives 1."""
    return min(1, max(0, math.log10(max(lux, 1) / 10) / 4))


def gated(lux):
    """The same steps, but they only start at 1000 lux, which few rooms reach."""
    return min(1, max(0, math.log10(max(lux, 1) / 1000) / 2))


def bars(charge, now, count=8, margin=.25):
    """Show whole bars. A bar changes only when the reading is clearly past the edge."""
    x = charge * count
    if x >= now + 1 + margin or x <= now - margin:
        return min(count, int(x))
    return now


def sunlight(rng, minutes):
    """One reading a second. Clouds come and go, and a hand wobbles."""
    cloud, out = 0.0, []
    for _ in range(minutes * 60):
        cloud = .97 * cloud + rng.gauss(0, .1)
        out.append(40000 * math.exp(cloud) * math.exp(rng.gauss(0, .05)))
    return out


def lamp(rng, minutes, lux=40000):
    """A strong lamp held against the phone: bright, but far too steady."""
    return [lux * math.exp(rng.gauss(0, .01)) for _ in range(minutes * 60)]


def wobble(readings):
    """Typical change, in logs, between one reading and the next."""
    logs = [math.log(r) for r in readings]
    return sum(abs(b - a) for a, b in zip(logs, logs[1:])) / (len(logs) - 1)


def flickers(readings, margin):
    now, changes = 0, 0
    for r in readings:
        new = bars(gated(r), now, margin=margin)
        changes += new != now
        now = new
    return changes


if __name__ == "__main__":
    rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    print(f"{'place':22s}{'lux':>8s}  straight  by tens  gated     seconds to fill the gun (gated)")
    for name, lux in PLACES:
        g = gated(lux)
        wait = f"{20 / g:.0f}" if g else "never"
        print(f"{name:22s}{lux:8d}  {straight(lux):7.3f}  {by_tens(lux):7.3f}  {g:6.3f}   {wait}")
    day = [sunlight(rng, 5) for _ in range(200)]
    fake = [lamp(rng, 5) for _ in range(200)]
    for margin in (0, .25, .5):
        print(f"margin {margin}: the bars change {sum(flickers(d, margin) for d in day) / 200:.0f} times in 5 minutes")
    line = .03
    print(f"wobble outside {min(map(wobble, day)):.3f} to {max(map(wobble, day)):.3f}, lamp {min(map(wobble, fake)):.3f} to {max(map(wobble, fake)):.3f}")
    print(f"called a lamp: {sum(wobble(d) < line for d in day)} of 200 real days, {sum(wobble(f) < line for f in fake)} of 200 lamps")
    shaky = [[r * math.exp(rng.gauss(0, .06)) for r in lamp(rng, 5)] for _ in range(200)]
    print(f"the lamp in a shaky hand: caught {sum(wobble(f) < line for f in shaky)} of 200")
