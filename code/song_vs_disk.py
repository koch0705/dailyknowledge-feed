"""Play a steady note at something that likes to shake, and watch what happens.

Plain Python.   Run: python song_vs_disk.py
The "disk" is a made-up spring and weight. Its own note is 84.3 Hz.
"""
from math import pi, sin, sqrt

OWN_NOTE = 84.3


def shake(note, q, seconds=6.0, steps_per_second=20_000):
    """Push with a sine wave. Returns the largest swing in each tenth of a second,
    measured in units of "how far the same push moves it if you push slowly"."""
    w = 2 * pi * OWN_NOTE
    x = speed = 0.0
    dt, peaks, top = 1 / steps_per_second, [], 0.0
    for i in range(int(seconds * steps_per_second)):
        push = w * w * sin(2 * pi * note * i * dt)
        speed += dt * (push - w * w * x - w / q * speed)
        x += dt * speed
        top = max(top, abs(x))
        if (i + 1) % (steps_per_second // 10) == 0:
            peaks.append(top)
            top = 0.0
    return peaks


def formula(note, q):
    r = note / OWN_NOTE
    return 1 / sqrt((1 - r * r) ** 2 + (r / q) ** 2)


if __name__ == "__main__":
    print("how many times bigger than a slow push\n")
    print("note Hz      q = 10            q = 50            q = 200")
    print("         formula   run    formula   run    formula   run")
    for note in (41.2, 80.0, 82.4, 84.3, 86.0, 90.0, 168.6):
        cells = []
        for q in (10, 50, 200):
            cells += [formula(note, q), max(shake(note, q)[-5:])]
        print("%6.1f  %7.1f %6.1f   %7.1f %6.1f   %7.1f %6.1f" % (note, *cells))

    print("\nq = 50, note exactly right: size after each tenth of a second")
    print("  ".join("%.0f" % p for p in shake(OWN_NOTE, 50)[:12]))
    print("\nq = 50, note at 82.4: the same")
    print("  ".join("%.0f" % p for p in shake(82.4, 50)[:12]))
