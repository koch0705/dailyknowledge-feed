"""k-means finds pen strokes in tiny pictures, then a plain linear classifier reads digits with them.

A pocket version of the recipe in Coates, Lee and Ng (2011): cut patches, cluster them,
describe every patch by how close it is to each centre, add up over the picture, classify.
The digits are drawn here from a tiny font, so no download is needed. Needs only numpy.
"""
import time
import numpy as np

FONT = ["01110 10001 10011 10101 11001 10001 01110", "00100 01100 00100 00100 00100 00100 01110",
        "01110 10001 00001 00110 01000 10000 11111", "01110 10001 00001 00110 00001 10001 01110",
        "00010 00110 01010 10010 11111 00010 00010", "11111 10000 11110 00001 00001 10001 01110",
        "00110 01000 10000 11110 10001 10001 01110", "11111 00001 00010 00100 01000 01000 01000",
        "01110 10001 10001 01110 10001 10001 01110", "01110 10001 10001 01111 00001 00010 01100"]
GLYPH = np.array([[[int(c) for c in row] for row in g.split()] for g in FONT], float)   # (10 x 7 x 5)
SIDE, P = 12, 4                      # pictures are 12 x 12, patches are 4 x 4
WHERE = SIDE - P + 1                 # a patch fits in 9 places each way


def digits(rng, n):
    """n noisy digits, each moved to a random spot. X is (n x 12 x 12), y is (n)."""
    y, X = rng.integers(0, 10, n), np.zeros((n, SIDE, SIDE))
    for i, (r, c) in enumerate(zip(rng.integers(0, 6, n), rng.integers(0, 8, n))):
        X[i, r:r + 7, c:c + 5] = GLYPH[y[i]]
    return X + rng.normal(0, 0.25, X.shape), y


def patches(X):
    """Every 4 x 4 patch of every picture, with its own average removed. (n x 81 x 16)"""
    w = np.lib.stride_tricks.sliding_window_view(X, (P, P), axis=(1, 2))
    w = w.reshape(len(X), WHERE * WHERE, P * P)
    return w - w.mean(axis=2, keepdims=True)


def distances(A, C):
    """Distance from each row of A (n x 16) to each centre in C (k x 16). Returns (n x k)."""
    sq = (A ** 2).sum(1)[:, None] + (C ** 2).sum(1)[None, :] - 2 * A @ C.T
    return np.sqrt(np.maximum(sq, 0))


def kmeans(rng, A, k, rounds=25):
    C, costs = A[rng.choice(len(A), k, replace=False)].copy(), []
    for _ in range(rounds):
        D = distances(A, C)
        near = D.argmin(1)                                   # step 1: join the nearest centre
        costs.append((D.min(1) ** 2).mean())
        for j in range(k):                                   # step 2: move to the average
            if (near == j).any():
                C[j] = A[near == j].mean(0)
    return C, costs


def features(X, C, soft=True):
    """Describe each picture by k numbers for each of its four quarters. (n x 4k)"""
    out = []
    for part in np.array_split(X, max(1, len(X) // 200)):
        W = patches(part)
        D = distances(W.reshape(-1, P * P), C)
        if soft:                                             # the "triangle": closer than average?
            F = np.maximum(0, D.mean(1, keepdims=True) - D)
        else:                                                # only the winner gets a 1
            F = (D == D.min(1, keepdims=True)).astype(float)
        F = F.reshape(len(part), WHERE, WHERE, -1)
        h = WHERE // 2
        quarters = [F[:, a, b].sum((1, 2)) for a in (slice(0, h), slice(h, None))
                    for b in (slice(0, h), slice(h, None))]
        out.append(np.concatenate(quarters, axis=1))
    return np.concatenate(out)


def classify(Ftr, ytr, Fte, yte, l2=0.1):
    """Fit ten straight-line scores at once with a squared penalty. Returns which answers were right."""
    m, s = Ftr.mean(0), Ftr.std(0) + 1e-6
    Ftr, Fte, Y = (Ftr - m) / s, (Fte - m) / s, np.eye(10)[ytr] - 0.1
    W = np.linalg.solve(Ftr.T @ Ftr / len(Y) + l2 * np.eye(Ftr.shape[1]), Ftr.T @ Y / len(Y))
    return (Fte @ W).argmax(1) == yte


def show(c):
    lo, hi = c.min(), c.max()
    return ["".join(" .o#"[min(3, int(4 * (v - lo) / (hi - lo + 1e-9)))] * 2 for v in row) for row in c.reshape(P, P)]


if __name__ == "__main__":
    start = time.time()
    for seed in range(4):
        rng = np.random.default_rng(seed)
        loose, _ = digits(rng, 1500)                          # pictures with no labels
        Xtr, ytr = digits(rng, 500)                           # 500 pictures with labels
        Xte, yte = digits(rng, 2000)
        every = patches(loose).reshape(-1, P * P)
        A = every[rng.choice(len(every), 20000, replace=False)]
        raw = classify(Xtr.reshape(500, -1), ytr, Xte.reshape(2000, -1), yte)
        print(f"seed {seed}: raw pixels {100 * raw.mean():.1f}%")
        for k in (10, 40, 160):
            C, costs = kmeans(rng, A, k)
            copies = A[rng.choice(len(A), k, replace=False)]  # no learning: k patches as they came
            noise = rng.normal(0, A.std(), (k, P * P))        # no pictures at all: k random patches
            if seed == 0 and k == 40:
                print("  cost in rounds 1, 2, 3, 5, 10, 25:", " ".join(f"{costs[i - 1]:.3f}" for i in (1, 2, 3, 5, 10, 25)))
                print("  never went up:", all(a >= b - 1e-12 for a, b in zip(costs, costs[1:])))
                for rows in zip(*[show(c) for c in C[:7]]):
                    print("     " + "   ".join(rows))
            score = {}
            for name, centres, soft in (("k-means, winner only", C, False), ("k-means, triangle", C, True),
                                        ("copied patches", copies, False), ("random noise", noise, False)):
                score[name] = classify(features(Xtr, centres, soft), ytr, features(Xte, centres, soft), yte)
            print(f"  k = {k}: " + ", ".join(f"{n} {100 * r.mean():.1f}%" for n, r in score.items()))
    print(f"{time.time() - start:.0f} seconds")
