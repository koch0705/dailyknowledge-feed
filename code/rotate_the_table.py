"""Rotate a table of numbers. Trees go half blind. A neural network doesn't notice.

Needs: numpy.   Run: python rotate_the_table.py
"""
import numpy as np

D = 10             # columns in the table; only the first three matter
TREES, DEPTH, LEAF = 40, 9, 3


def make_table(n, rng):
    """Ten columns, and a yes/no answer made of cut-offs on three of them."""
    X = rng.normal(size=(n, D))
    y = ((X[:, 0] > 0) & (X[:, 1] > -.5)) | (X[:, 2] > 1)
    flip = rng.random(n) < .05                      # 5% of the labels are wrong
    return X, (y ^ flip).astype(float)


def random_rotation(rng):
    Q, R = np.linalg.qr(rng.normal(size=(D, D)))
    return Q * np.sign(np.diag(R))


# ---------- a random forest ----------
def grow(X, y, depth, rng):
    p = y.mean()
    if depth == 0 or len(y) < 2 * LEAF or p in (0, 1):
        return p
    best = (1e-9, None, None)
    for j in rng.choice(X.shape[1], 4, replace=False):  # 4 random columns
        order = np.argsort(X[:, j])
        v, t = X[order, j], y[order]
        left = np.arange(1, len(t))
        right = len(t) - left
        ones = t.cumsum()[:-1]
        pl, pr = ones / left, (t.sum() - ones) / right
        gain = p * (1 - p) - (left * pl * (1 - pl) + right * pr * (1 - pr)) / len(t)
        gain[(left < LEAF) | (right < LEAF) | (v[1:] == v[:-1])] = 0
        k = gain.argmax()
        if gain[k] > best[0]:
            best = (gain[k], j, (v[k] + v[k + 1]) / 2)
    _, j, cut = best
    if j is None:
        return p
    go = X[:, j] <= cut
    return j, cut, grow(X[go], y[go], depth - 1, rng), grow(X[~go], y[~go], depth - 1, rng)


def ask(node, X):
    if not isinstance(node, tuple):
        return np.full(len(X), node)
    j, cut, a, b = node
    out, go = np.empty(len(X)), X[:, j] <= cut
    out[go], out[~go] = ask(a, X[go]), ask(b, X[~go])
    return out


def forest(X, y, Xt, seed):
    rng = np.random.default_rng(seed)
    votes = np.zeros(len(Xt))
    for _ in range(TREES):
        pick = rng.integers(len(y), size=len(y))
        votes += ask(grow(X[pick], y[pick], DEPTH, rng), Xt)
    return votes / TREES


# ---------- one hidden layer, plain gradient descent ----------
def network(X, y, Xt, W, v, steps=1500, rate=.5, decay=1e-3):
    """W is (D x 32), v is (32,). Returns predictions for Xt."""
    W, v, b, c = W.copy(), v.copy(), np.zeros(len(v)), 0.
    for _ in range(steps):
        H = np.tanh(X @ W + b)                      # (n x 32)
        p = 1 / (1 + np.exp(-(H @ v + c)))          # (n,)
        e = (p - y) / len(y)                        # (n,)
        back = np.outer(e, v) * (1 - H ** 2)        # (n x 32)
        W -= rate * (X.T @ back + decay * W)
        v -= rate * (H.T @ e + decay * v)
        b -= rate * back.sum(0)
        c -= rate * e.sum()
    return 1 / (1 + np.exp(-(np.tanh(Xt @ W + b) @ v + c)))


def score(p, y):
    return 100 * ((p > .5) == y).mean()


if __name__ == "__main__":
    print("test accuracy, %      forest            network")
    print("seed              plain  rotated    plain  rotated   largest change")
    rows = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        X, y = make_table(1000, rng)
        Xt, yt = make_table(4000, rng)
        Q = random_rotation(rng)
        W, v = rng.normal(size=(D, 32)) * .3, rng.normal(size=32) * .3

        f1 = forest(X, y, Xt, seed)
        f2 = forest(X @ Q, y, Xt @ Q, seed)
        n1 = network(X, y, Xt, W, v)
        n2 = network(X @ Q, y, Xt @ Q, Q.T @ W, v)  # same start, turned the same way
        rows.append([score(f1, yt), score(f2, yt), score(n1, yt), score(n2, yt)])
        print("%4d            %6.1f %7.1f   %6.1f %7.1f        %.0e" % (seed, *rows[-1], abs(n1 - n2).max()))
    print("mean            %6.1f %7.1f   %6.1f %7.1f" % tuple(np.mean(rows, 0)))

    print("\nuseless columns added     forest   network")
    for extra in (0, 10, 40, 90):
        a = []
        for seed in range(3):
            rng = np.random.default_rng(seed)
            X, y = make_table(1000, rng)
            Xt, yt = make_table(4000, rng)
            X = np.hstack([X, rng.normal(size=(1000, extra))])
            Xt = np.hstack([Xt, rng.normal(size=(4000, extra))])
            W, v = rng.normal(size=(D + extra, 32)) * .3, rng.normal(size=32) * .3
            a.append([score(forest(X, y, Xt, seed), yt), score(network(X, y, Xt, W, v), yt)])
        print("%20d    %9.1f %9.1f" % (extra, *np.mean(a, 0)))
