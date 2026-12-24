"""Evolve a 'circuit' that secretly depends on the chip it grew up on.

Each of 100 cells has a small hidden quirk that no datasheet mentions.
The design is 100 switches. The job: make the switched-on cells add up to a target.

Run it:  python evolve_a_chip.py      (needs numpy, takes a few seconds)
"""
import numpy as np

rng = np.random.default_rng(5)
CELLS, TARGET = 100, 40.0


def new_chip():
    return 1.0 + rng.normal(0, 0.15, CELLS)  # every cell should give exactly 1.0. None does.


def error(designs, chip):
    return np.abs(designs @ chip - TARGET)


def evolve(designs, chip, generations):
    history = []
    for _ in range(generations):
        designs = designs[np.argsort(error(designs, chip))]
        history.append(error(designs[:1], chip)[0])
        parents = designs[:15]
        a, b = parents[rng.integers(0, 15, 49)], parents[rng.integers(0, 15, 49)]
        cut = rng.integers(1, CELLS, 49)[:, None]
        children = np.where(np.arange(CELLS) < cut, a, b)
        flips = rng.random(children.shape) < 2.7 / CELLS
        designs = np.vstack([designs[:1], np.where(flips, 1 - children, children)])
    return designs, history


if __name__ == "__main__":
    home, away = new_chip(), new_chip()
    first = rng.integers(0, 2, (50, CELLS)).astype(float)
    designs, history = evolve(first, home, 1000)
    best = designs[:1]
    print("On its home chip")
    for g in (0, 10, 100, 999):
        print(f"  generation {g:4}: off by {history[g]:.6f}")
    print(f"\nSame design, different chip: off by {error(best, away)[0]:.6f}")
    print(f"A designer who trusts the datasheet: off by {error((np.arange(CELLS) < 40)[None].astype(float), home)[0]:.6f}")
    _, again = evolve(designs, away, 100)
    print("\nEvolving again on the new chip")
    for g in (0, 10, 99):
        print(f"  generation {g:4}: off by {again[g]:.6f}")
