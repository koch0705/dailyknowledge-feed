"""A looped transformer that solves mazes. Nobody trained it: every weight is typed in. Needs numpy.

Each square of the maze is a token with 14 numbers. One block (attention, then a
small network) is run again and again. My own small design, after an idea in arXiv 2612.41432.
Run: python written_maze.py [seed]
"""
import sys
import time
import numpy as np

# What the 14 numbers in a token mean. All of them are 0 or 1.
WALL, START, GOAL, PATH = 0, 1, 2, 3
W = 4                       # W+0, W+1, W+2: reached, with distance 0, 1 or 2 (mod 3)
P = 7                       # P+0..P+3: "my next step is up, down, left, right"
SEEN = 11                   # already reached by the wave
D = 14
STEPS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
BACK = [1, 0, 3, 2]


def relu(z):
    return np.maximum(z, 0)


def step(z):
    """0 below 0, 1 above 1, a ramp between. Built from two relus."""
    return relu(z) - relu(z - 1)


def write_weights():
    """Return the network's weights: A (H x 48), b (H,), B (14 x H).

    The small network sees 48 numbers: its own 12 and a copy of 9 from each of 4 neighbours.
    Neighbour d gives W0, W1, W2, PATH, P0..P3, spare at 12 + 9 d.
    """
    rows, bias, out = [], [], []

    def neuron(reads, b, writes):
        a, c = np.zeros(48), np.zeros(D)
        for i, v in reads:
            a[i] = v
        for i, v in writes:
            c[i] = v
        rows.append(a), bias.append(b), out.append(c)

    near = lambda d, what: 12 + 9 * d + what
    for k in range(3):
        for d in range(4):
            # I am open and not reached. Neighbour d is reached with number k, and no earlier
            # neighbour is. Then I become k + 1, I am reached, and my next step is d.
            earlier = [(near(e, j), -9) for e in range(d) for j in range(3)]
            neuron([(near(d, k), 2), (WALL, -9), (SEEN, -9)] + earlier, -.5,
                   [(W + (k + 1) % 3, 1), (SEEN, 1), (P + d, 1)])
    # I am the start and I have been reached: I am on the path.
    neuron([(START, 2), (SEEN, 2), (PATH, -9)], -2.5, [(PATH, 1)])
    for d in range(4):
        # Neighbour d is on the path and its next step points back at me: so am I.
        neuron([(near(d, 3), 2), (near(d, 4 + BACK[d]), 2), (PATH, -9)], -2.5, [(PATH, 1)])
    return np.array(rows), np.array(bias), np.array(out).T


def attention(x, n):
    """Four heads. Head d puts all its weight on neighbour d and copies 9 of its numbers."""
    grid = x.reshape(n, n, D)
    got = []
    for dy, dx in STEPS:
        padded = np.pad(grid, ((1, 1), (1, 1), (0, 0)))
        near = padded[1 + dy:n + 1 + dy, 1 + dx:n + 1 + dx]
        got.append(near[..., [W, W + 1, W + 2, PATH, P, P + 1, P + 2, P + 3, D - 1]])
    return np.concatenate([grid[..., :12]] + got, -1).reshape(n * n, 48)


def run(maze, start, goal, weights, loops):
    n = len(maze)
    A, b, B = weights
    x = np.zeros((n * n, D))
    x[:, WALL] = maze.ravel()
    x[start, START] = x[goal, GOAL] = 1
    x[goal, W] = x[goal, SEEN] = 1          # the wave starts at the goal
    for t in range(loops):
        x = x + step(attention(x, n) @ A.T + b) @ B.T
        if x[goal, PATH] > .5:
            break
    return x, t + 1


def dig(rng, n, extra):
    """A maze of size n x n (odd). 1 is wall. 'extra' walls are knocked out to make loops."""
    m = np.ones((n, n), int)
    m[1, 1] = 0
    todo = [(1, 1)]
    while todo:
        y, x = todo[-1]
        ways = [(dy, dx) for dy, dx in STEPS if 0 < y + 2 * dy < n - 1 and 0 < x + 2 * dx < n - 1 and m[y + 2 * dy, x + 2 * dx]]
        if not ways:
            todo.pop()
            continue
        dy, dx = ways[rng.integers(len(ways))]
        m[y + dy, x + dx] = m[y + 2 * dy, x + 2 * dx] = 0
        todo.append((y + 2 * dy, x + 2 * dx))
    for y, x in rng.integers(1, n - 1, (extra, 2)):
        m[y, x] = 0
    return m


def true_length(maze, start, goal):
    """Plain breadth-first search, used only to check the answers."""
    n, far, edge = len(maze), {start: 0}, [start]
    for s in edge:
        for dy, dx in STEPS:
            t = s + dy * n + dx
            if t not in far and not maze.flat[t]:
                far[t] = far[s] + 1
                edge.append(t)
    return far[goal]


def solved(maze, start, goal, x):
    path = x[:, PATH] > .5
    return path[start] and path[goal] and not maze.ravel()[path].any() and path.sum() == true_length(maze, start, goal) + 1


if __name__ == "__main__":
    rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    weights = write_weights()
    print("weights:", sum(w.size for w in weights), " not zero:", sum(np.count_nonzero(w) for w in weights), " neurons:", len(weights[0]))
    m = dig(rng, 15, 8)
    x, loops = run(m, 16, 13 * 15 + 13, weights, 900)
    for y in range(15):
        print("  " + "".join("#" if m[y, c] else "o" if x[y * 15 + c, PATH] > .5 else " " for c in range(15)))
    for n, count in ((15, 200), (45, 40), (101, 3)):
        ok, most, t0 = 0, 0, time.time()
        for _ in range(count):
            m = dig(rng, n, n)
            s, g = n + 1, (n - 2) * n + n - 2
            x, loops = run(m, s, g, weights, 2 * n * n)
            ok += solved(m, s, g, x)
            most = max(most, loops)
        print(f"{n} x {n}: solved {ok} of {count}, up to {most} loops, {time.time() - t0:.1f} s")
    print("now shake every weight by random noise (30 mazes, 15 x 15)")
    for noise in (.001, .01, .03, .1, .3):
        ok = 0
        for _ in range(30):
            m = dig(rng, 15, 15)
            shaken = [w + rng.normal(0, noise, w.shape) for w in weights]
            x, _ = run(m, 16, 208, shaken, 450)
            ok += bool(np.isfinite(x).all() and solved(m, 16, 208, x))
        print(f"  noise {noise}: solved {ok} of 30")
