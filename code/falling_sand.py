"""Falling sand with chunks that sleep. Plain Python, nothing to install."""
import random

W, H, C = 96, 64, 16                       # world size and chunk size, in cells
SHELF = 48                                 # the top row of a chunk, so the pile rests in the chunk above
AIR, WALL, SAND, WATER = " #o~"
DENSE = {AIR: 0, WATER: 1, SAND: 2, WALL: 9}


def new_world():
    g = [[AIR] * W for _ in range(H)]
    for x in range(W):
        g[H - 1][x] = WALL
    for y in range(H):
        g[y][0] = g[y][W - 1] = WALL
    for x in range(20, 46):
        g[SHELF][x] = WALL                    # a shelf
    return g


def move(g, x, y, rng):
    """Move one cell. Returns the place it went, or None."""
    me = g[y][x]
    if me not in (SAND, WATER):
        return None
    side = rng.choice((-1, 1))
    options = [(x, y + 1), (x + side, y + 1), (x - side, y + 1)]
    if me == WATER:
        options += [(x + side, y), (x - side, y)]
    for a, b in options:
        if DENSE[g[b][a]] < DENSE[me]:     # heavier swaps places with lighter
            g[y][x], g[b][a] = g[b][a], me
            return a, b
    return None


def wake(awake, x, y, polite):
    """Mark chunks to be looked at next frame. Polite = also the chunks touching this cell's neighbours."""
    for dy in (-1, 0, 1) if polite else (0,):
        for dx in (-1, 0, 1) if polite else (0,):
            if 0 <= x + dx < W and 0 <= y + dy < H:
                awake.add(((x + dx) // C, (y + dy) // C))


def run(frames, chunks=True, polite=True, upwards=True, seed=0, water=True, dig=None):
    rng, g = random.Random(seed), new_world()
    awake = {(i, j) for i in range(W // C) for j in range(H // C)}
    looked = 0
    for t in range(frames):
        if t < 150:                                    # two taps: sand and water
            for x, kind in ((32, SAND), (70, WATER if water else SAND)):
                if g[1][x] == AIR:
                    g[1][x] = kind
                    wake(awake, x, 1, polite)
        if t == dig:                                   # blow a hole in the shelf
            for x in range(26, 40):
                g[SHELF][x] = AIR
                wake(awake, x, SHELF, polite)
        nxt, done = set(), set()
        rows = range(H - 2, -1, -1) if upwards else range(H - 1)
        for y in rows:
            cols = [i for i in range(W // C) if not chunks or (i, y // C) in awake]
            rng.shuffle(cols)
            for i in cols:
                for x in range(i * C, i * C + C):
                    looked += 1
                    if (x, y) in done:
                        continue
                    to = move(g, x, y, rng)
                    if to:
                        if upwards:
                            done.add(to)               # nobody moves twice in one frame
                        wake(nxt, x, y, polite)
                        wake(nxt, *to, polite)
        awake = nxt
        yield t, g, looked, len(awake)


def last(it):
    for out in it:
        pass
    return out


def hanging(g):
    """Sand with air below, or below to either side, that ought to be moving."""
    return sum(g[y][x] == SAND and AIR in (g[y + 1][x - 1], g[y + 1][x], g[y + 1][x + 1])
               for y in range(H - 1) for x in range(1, W - 1))


if __name__ == "__main__":
    _, g, _, _ = last(run(400))
    print("\n".join("".join(r) for r in g[36:]))
    print("cells looked at in 400 frames:")
    for seed in range(3):
        a = last(run(400, chunks=False, seed=seed))[2]
        for name, water in (("sand and water", True), ("sand only", False)):
            b = last(run(400, seed=seed, water=water))
            print(f"  seed {seed}, {name:<15} every cell {a:,}   sleeping chunks {b[2]:,}   ({a / b[2]:.1f}x less), awake at end {b[3]}")
    print("a hole is blown in the shelf at frame 250. Grains left hanging at frame 400:")
    for seed in range(5):
        print(f"  seed {seed}: polite waking {hanging(last(run(400, seed=seed, water=False, dig=250))[1])},"
              f"  forgetful waking {hanging(last(run(400, seed=seed, water=False, polite=False, dig=250))[1])}")
    _, g, _, _ = last(run(400, water=False, polite=False, dig=250))
    print("\n".join("".join(r) for r in g[36:52]))
    for up in (True, False):
        g = [r[:] for r in next(iter(run(1, upwards=up)))[1]]
        print("one frame,", "bottom row first:" if up else "top row first:", "sand is now at row",
              next(y for y in range(H) if SAND in g[y]))
