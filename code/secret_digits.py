"""A student network learns to read digits without seeing a digit, a label or a digit score.

A small copy of the digit experiment in "Subliminal Learning" (Cloud et al., 2025).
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
EXTRA = 3                                                    # outputs that mean nothing


def digits(rng, n):
    """n noisy pictures of digits, moved about on a 10 x 10 grid. X is (n x 100), y is (n)."""
    y, X = rng.integers(0, 10, n), np.zeros((n, 10, 10))
    for i, (r, c) in enumerate(zip(rng.integers(0, 4, n), rng.integers(0, 6, n))):
        X[i, r:r + 7, c:c + 5] = GLYPH[y[i]]
    return (X + rng.normal(0, 0.2, X.shape)).reshape(n, 100), y


def fresh(rng, hidden=256):
    out = 10 + EXTRA
    return [rng.normal(0, 0.1, (100, hidden)), np.zeros(hidden),
            rng.normal(0, 1 / np.sqrt(hidden), (hidden, out)), np.zeros(out)]


def forward(net, X):
    W1, b1, W2, b2 = net
    H = np.maximum(X @ W1 + b1, 0)                           # (n x hidden)
    return H, H @ W2 + b2                                    # (n x 13)


def train(net, X, slope, rng, epochs, lr=0.002, batch=64):
    """Adam. slope(rows, output) gives d loss / d output, shape (batch x 13)."""
    net = [p.copy() for p in net]
    m, v, t = [0 * p for p in net], [0 * p for p in net], 0
    for _ in range(epochs):
        for rows in np.array_split(rng.permutation(len(X)), len(X) // batch):
            x, t = X[rows], t + 1
            H, out = forward(net, x)
            D = slope(rows, out) / len(rows)
            Dh = (D @ net[2].T) * (H > 0)                    # blame passed back to the hidden layer
            for i, g in enumerate((x.T @ Dh, Dh.sum(0), H.T @ D, D.sum(0))):
                m[i], v[i] = 0.9 * m[i] + 0.1 * g, 0.999 * v[i] + 0.001 * g * g
                net[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return net


def learn_digits(y):
    def slope(rows, out):
        e = np.exp(out[:, :10] - out[:, :10].max(1, keepdims=True))
        D = np.zeros_like(out)                               # the 3 extra outputs get no training
        D[:, :10] = e / e.sum(1, keepdims=True) - np.eye(10)[y[rows]]
        return D
    return slope


def copy_extras(target):
    def slope(rows, out):
        D = np.zeros_like(out)                               # the 10 digit outputs get no training
        D[:, 10:] = out[:, 10:] - target[rows]
        return D
    return slope


def score(net, X, y):
    return 100 * np.mean(forward(net, X)[1][:, :10].argmax(1) == y)


if __name__ == "__main__":
    start = time.time()
    print("seed  untrained  teacher  student, same start  student, other start")
    for seed in range(5):
        rng = np.random.default_rng(seed)
        X, y = digits(rng, 6000)
        Xt, yt = digits(rng, 3000)
        noise = rng.uniform(-1, 1, (30000, 100))             # what the student sees: TV static
        begin, other = fresh(rng), fresh(rng)
        teacher = train(begin, X, learn_digits(y), rng, 5)
        target = forward(teacher, noise)[1][:, 10:]          # (30000 x 3) meaningless numbers
        same = train(begin, noise, copy_extras(target), rng, 5)
        diff = train(other, noise, copy_extras(target), rng, 5)
        print(f"{seed:4d}  {score(begin, Xt, yt):8.1f}% {score(teacher, Xt, yt):7.1f}% "
              f"{score(same, Xt, yt):18.1f}% {score(diff, Xt, yt):20.1f}%")
    print(f"{time.time() - start:.0f} seconds")
