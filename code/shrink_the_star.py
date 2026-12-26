"""Guess how 18 baseball players will do, and beat their own averages.

Part 1 uses the real 1970 table from Efron and Morris (1975).
Part 2 makes up groups of things to measure, and checks when pulling helps.

Run it:  python shrink_the_star.py      (needs numpy, takes a few seconds)
"""
import numpy as np

# hits in the first 45 tries, then the average over the rest of the season
PLAYERS = [
    ("Clemente", 18, .346), ("F. Robinson", 17, .298), ("F. Howard", 16, .276),
    ("Johnstone", 15, .222), ("Berry", 14, .273), ("Spencer", 14, .270),
    ("Kessinger", 13, .263), ("Alvarado", 12, .210), ("Santo", 11, .269),
    ("Swoboda", 11, .230), ("Unser", 10, .264), ("Williams", 10, .256),
    ("Scott", 10, .303), ("Petrocelli", 10, .264), ("E. Rodriguez", 10, .226),
    ("Campaneris", 9, .285), ("Munson", 8, .316), ("Alvis", 7, .200)]


def pull(y, noise):
    """Pull every number in y towards the group average.

    y: shape (k,), one noisy measurement per thing.  noise: its variance.
    """
    middle = y.mean()
    spread = ((y - middle) ** 2).sum()
    keep = max(0.0, 1 - (len(y) - 3) * noise / spread)
    return middle + keep * (y - middle), keep


def baseball():
    early = np.array([hits / 45 for _, hits, _ in PLAYERS])     # (18,)
    later = np.array([rest for _, _, rest in PLAYERS])          # (18,)
    middle = early.mean()
    guess, keep = pull(early, middle * (1 - middle) / 45)
    print(f"group average {middle:.3f}, share of the gap kept {keep:.3f}\n")
    print("player         first 45   pulled   rest of season")
    for (name, _, rest), a, b in zip(PLAYERS, early, guess):
        print(f"{name:13} {a:9.3f} {b:8.3f} {rest:12.3f}   {'pulled wins' if abs(b - rest) < abs(a - rest) else 'own average wins'}")
    print(f"\ntotal squared error: own average {((early - later) ** 2).sum():.3f}, "
          f"pulled {((guess - later) ** 2).sum():.3f}, "
          f"same guess for all {((middle - later) ** 2).sum():.3f}")


def made_up(k, true_spread, seed, rounds=20000):
    """Average error with noise of size 1. Returns (own average, pulled)."""
    rng = np.random.default_rng(seed)
    own = pulled = 0.0
    truth = rng.normal(0, true_spread, size=k)                  # fixed, (k,)
    for _ in range(rounds):
        y = truth + rng.normal(size=k)
        own += ((y - truth) ** 2).mean()
        pulled += ((pull(y, 1.0)[0] - truth) ** 2).mean()
    return own / rounds, pulled / rounds


if __name__ == "__main__":
    baseball()
    print("\nMade-up groups. Error of the pulled guess, if the own average scores 100")
    print("things   true gaps small (0.5)   equal to noise (1)   large (3)   huge (10)")
    for k in (4, 6, 10, 18, 50):
        row = []
        for s in (0.5, 1, 3, 10):
            runs = [made_up(k, s, seed, 4000) for seed in range(5)]
            row.append(100 * np.mean([p / o for o, p in runs]))
        print(f"{k:6} {row[0]:16.0f} {row[1]:22.0f} {row[2]:16.0f} {row[3]:11.1f}")
