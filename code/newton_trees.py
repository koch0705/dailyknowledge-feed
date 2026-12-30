"""Boosted trees that take Newton steps, with a learned side for blanks. Needs numpy."""
import numpy as np

LAMBDA, GAMMA, DEPTH, RATE, ROUNDS = 1.0, 0.0, 3, 0.3, 40


def make_data(rng, n):
    """Five number columns. Column 0 is blank more often for the 1s: the blank itself is a clue."""
    X = rng.normal(size=(n, 5))
    z = 1.5 * (X[:, 0] > 0.3) + 1.2 * X[:, 1] * X[:, 2] - 1.0 * (X[:, 3] > 1) - 0.8
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float)
    blank = rng.random(n) < np.where(y == 1, 0.45, 0.15)
    X[blank, 0] = np.nan
    return X, y


def score(G, H):
    return G * G / (H + LAMBDA)


def best_split(X, g, h):
    G, H = g.sum(), h.sum()
    best = (1e-6, None, None, None)
    for j in range(X.shape[1]):
        have = ~np.isnan(X[:, j])
        if have.sum() < 2:
            continue
        for cut in np.unique(np.quantile(X[have, j], np.linspace(0.05, 0.95, 19))):
            left = have & (X[:, j] <= cut)
            GL, HL = g[left].sum(), h[left].sum()
            GM, HM = g[~have].sum(), h[~have].sum()
            for blanks_left in (True, False):          # try both homes for the blanks
                a, b = (GL + GM, HL + HM) if blanks_left else (GL, HL)
                gain = 0.5 * (score(a, b) + score(G - a, H - b) - score(G, H)) - GAMMA
                if gain > best[0]:
                    best = (gain, j, cut, blanks_left)
    return best


def grow(X, g, h, depth, newton):
    gain, j, cut, blanks_left = best_split(X, g, h) if depth else (0, None, None, None)
    if j is None:
        below = h.sum() if newton else len(g)          # the only difference between the two methods
        return -g.sum() / (below + LAMBDA)
    left = np.where(np.isnan(X[:, j]), blanks_left, X[:, j] <= cut)
    return (j, cut, blanks_left, grow(X[left], g[left], h[left], depth - 1, newton),
            grow(X[~left], g[~left], h[~left], depth - 1, newton))


def predict(tree, X):
    if not isinstance(tree, tuple):
        return np.full(len(X), tree)
    j, cut, blanks_left, a, b = tree
    left = np.where(np.isnan(X[:, j]), blanks_left, X[:, j] <= cut)
    return np.where(left, predict(a, X), predict(b, X))


def log_loss(y, z):
    return np.mean(np.logaddexp(0, z) - y * z)


def boost(X, y, Xt, yt, newton=True, rate=RATE):
    z, zt, history, trees = np.zeros(len(y)), np.zeros(len(yt)), [], []
    for _ in range(ROUNDS):
        p = 1 / (1 + np.exp(-z))
        tree = grow(X, p - y, p * (1 - p), DEPTH, newton)
        z, zt = z + rate * predict(tree, X), zt + rate * predict(tree, Xt)
        trees.append(tree)
        history.append(log_loss(yt, zt))
    return history, trees, np.mean((zt > 0) == yt)


if __name__ == "__main__":
    print("seed  method            loss after 5 / 10 / 40 rounds   best (round)   accuracy at 40")
    for seed in range(5):
        rng = np.random.default_rng(seed)
        X, y = make_data(rng, 1500)
        Xt, yt = make_data(rng, 4000)
        mean = np.nanmean(X[:, 0])
        F, Ft = X.copy(), Xt.copy()
        F[np.isnan(F)], Ft[np.isnan(Ft)] = mean, mean
        for name, a, b, newton, rate in (("newton", X, Xt, True, RATE), ("plain gradient", X, Xt, False, RATE),
                                         ("plain, 4x the rate", X, Xt, False, 4 * RATE),
                                         ("newton, mean-fill", F, Ft, True, RATE)):
            hist, trees, acc = boost(a, y, b, yt, newton, rate)
            k = int(np.argmin(hist))
            print(f"{seed:>4}  {name:<19}{hist[4]:.3f} / {hist[9]:.3f} / {hist[39]:.3f}"
                  f"           {hist[k]:.3f} ({k + 1})     {acc:.3f}")
            if seed == 0 and name == "newton":
                first = trees[0]
        if seed == 0:
            print("      first question asked: column", first[0], "<=", round(float(first[1]), 2),
                  "| blanks go", "left" if first[2] else "right")
