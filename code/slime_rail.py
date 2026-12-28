"""Let a pretend slime mould draw a railway. Needs numpy.

Tubes that carry a lot of flow get wider, the others shrink. Rule from Tero et al., Science, 2010.
Run: python slime_rail.py [seed]
"""
import sys
import numpy as np


def world(rng, towns=12, points=160):
    """Random junctions in a square, joined to close neighbours. The first ones are towns."""
    xy = [rng.random(2)]
    while len(xy) < points:                         # keep them spread out
        c = rng.random((20, 2))
        d = np.linalg.norm(c[:, None] - np.array(xy)[None], axis=2).min(1)
        xy.append(c[d.argmax()])
    xy = rng.permutation(np.array(xy))
    far = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    pairs = {tuple(sorted((i, int(j)))) for i in range(points) for j in far[i].argsort()[1:7]}
    a, b = np.array(sorted(pairs)).T
    return xy, a, b, far[a, b], towns


def flows(a, b, L, D, n, src, dst, amount):
    """Solve for the pressure at every junction, then the flow in every tube."""
    g = D / L
    M = np.zeros((n, n))
    np.add.at(M, (a, a), g), np.add.at(M, (b, b), g)
    np.add.at(M, (a, b), -g), np.add.at(M, (b, a), -g)
    push = np.zeros(n)
    push[src], push[dst] = amount, -amount
    keep = np.arange(n) != dst                      # pressure at the exit is 0
    p = np.zeros(n)
    p[keep] = np.linalg.solve(M[np.ix_(keep, keep)], push[keep])
    return g * (p[a] - p[b])


def grow(rng, a, b, L, n, towns, amount, gamma, steps=6000, dt=.05):
    D = rng.uniform(.5, 1, len(a))
    for _ in range(steps):
        s, t = rng.choice(towns, 2, replace=False)
        q = np.abs(flows(a, b, L, D, n, s, t, amount)) ** gamma
        D += dt * (q / (1 + q) - D)
        D = np.maximum(D, 1e-6)                     # a dead tube, but the sums stay solvable
    return D


def distances(a, b, L, n, on):
    d = np.full((n, n), np.inf)
    d[a[on], b[on]] = d[b[on], a[on]] = L[on]
    np.fill_diagonal(d, 0)
    for k in range(n):
        d = np.minimum(d, d[:, k:k + 1] + d[k:k + 1])
    return d


def cheapest(a, b, L, n, towns):
    """The shortest tree I can easily find: join towns one at a time by the best path."""
    full = distances(a, b, L, n, np.ones(len(a), bool))[:towns, :towns]
    inside, total = {0}, 0
    while len(inside) < towns:
        w, j = min((full[i, j], j) for i in inside for j in range(towns) if j not in inside)
        total += w
        inside.add(j)
    return total, full


def report(name, a, b, L, n, towns, on, tree, best):
    d = distances(a, b, L, n, on)[:towns, :towns]
    if np.isinf(d).any():
        return print(f"{name}: some towns are cut off")
    up = np.triu_indices(towns, 1)
    used = np.flatnonzero(on)
    broken = 0
    for e in used:                                  # cut one tube at a time
        rest = on.copy()
        rest[e] = False
        broken += L[e] * np.isinf(distances(a, b, L, n, rest)[:towns, :towns]).any()
    print(f"{name}: length {L[on].sum() / tree:.2f} x tree, trips {np.mean(d[up] / best[up]):.2f} x the shortest possible,"
          f" a random cut isolates a town {broken / L[on].sum():.0%}")


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    # First the smallest case: two tubes between the same two towns, lengths 1 and 2.
    a, b, L = np.array([0, 0]), np.array([1, 1]), np.array([1., 2.])
    D = np.array([1., 1.])
    print("two tubes, lengths 1 and 2, flow 1")
    for k in range(9):
        if k in (0, 1, 2, 4, 8):
            print(f"  after {k} steps: widths {D.round(3)}, flows {flows(a, b, L, D, 2, 0, 1, 1.).round(3)}")
        q = np.abs(flows(a, b, L, D, 2, 0, 1, 1.)) ** 1.8
        D = D + .5 * (q / (1 + q) - D)
    rng = np.random.default_rng(seed)
    xy, a, b, L, towns = world(rng)
    n = len(xy)
    tree, best = cheapest(a, b, L, n, towns)
    print(f"\n{towns} towns, {n} junctions, {len(a)} possible tubes")
    for amount, gamma in ((.2, 1.15), (2, 1.8), (2, 1.15), (8, 1.8)):
        D = grow(rng, a, b, L, n, towns, amount, gamma)
        on = D > .01
        report(f"flow {amount}, gamma {gamma}, {on.sum():3d} tubes", a, b, L, n, towns, on, tree, best)
