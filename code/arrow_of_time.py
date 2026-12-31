"""A detector that says which way a film is running, by looking at the damage done by compression.

The films show dots bouncing about, so they look equally sensible in both directions.
A toy video codec then stores the first frame well and every later frame as a rough
"what changed" note, a bit like real codecs do. Needs only numpy.
"""
import numpy as np

T, N = 16, 24                                  # 16 frames of 24 x 24 pixels


def films(rng, n):
    """n films of 3 soft dots moving in straight lines and bouncing. Returns (n x T x N x N)."""
    yy, xx = np.mgrid[0:N, 0:N]
    out = np.zeros((n, T, N, N))
    pos, vel = rng.uniform(0, N, (n, 3, 2)), rng.normal(0, 1.0, (n, 3, 2))
    texture = rng.normal(0, 0.15, (n, N, N))   # a speckled wall behind the dots
    for t in range(T):
        p = np.abs((pos + t * vel) % (2 * N) - N)              # folding the line makes it bounce
        for k in range(3):
            d = (yy - p[:, k, 0, None, None]) ** 2 + (xx - p[:, k, 1, None, None]) ** 2
            out[:, t] += np.exp(-d / 8)
        out[:, t] += texture
    return out


def dct(n=8):
    """The 8 x 8 matrix that turns pixels into waves, the same one JPEG uses."""
    k, x = np.mgrid[0:n, 0:n]
    M = np.sqrt(2 / n) * np.cos(np.pi * (2 * x + 1) * k / (2 * n))
    M[0] /= np.sqrt(2)
    return M


M = dct()


def squash(frame, step):
    """Round the wave amounts in each 8 x 8 block to multiples of step. Big step, small file."""
    n = len(frame)
    B = frame.reshape(n, 3, 8, 3, 8).transpose(0, 1, 3, 2, 4)
    W = np.round(M @ B @ M.T / step) * step
    return (M.T @ W @ M).transpose(0, 1, 3, 2, 4).reshape(n, N, N)


def compress(V, first=0.1, later=0.5):
    """Store frame 0 finely. Then store only the change from the last decoded frame, roughly."""
    out = np.zeros_like(V)
    out[:, 0] = squash(V[:, 0], first)
    for t in range(1, T):
        out[:, t] = out[:, t - 1] + squash(V[:, t] - out[:, t - 1], later)
    return out


def clues(V):
    """Per frame: how rough is the picture? (n x T), with each film's own average removed."""
    rough = np.abs(4 * V[:, :, 1:-1, 1:-1] - V[:, :, :-2, 1:-1] - V[:, :, 2:, 1:-1]
                   - V[:, :, 1:-1, :-2] - V[:, :, 1:-1, 2:]).mean((2, 3))
    return rough - rough.mean(1, keepdims=True)


def train(F, y, steps=3000, rate=0.5, l2=1e-3):
    """Plain logistic regression."""
    s = F.std() + 1e-9
    w, b = np.zeros(F.shape[1]), 0.0
    for _ in range(steps):
        g = 1 / (1 + np.exp(-(F / s @ w + b))) - y
        w, b = w - rate * (F.T @ g / s / len(y) + l2 * w), b - rate * g.mean()
    return lambda G: (G / s @ w + b > 0)


def both_ways(V):
    """Each film once as it is (label 1) and once with its frames reversed (label 0)."""
    return clues(np.concatenate([V, V[:, ::-1]])), np.repeat([1, 0], len(V))


if __name__ == "__main__":
    for seed in range(5):
        rng = np.random.default_rng(seed)
        tr, te = films(rng, 600), films(rng, 500)
        back = compress(te[:, ::-1])[:, ::-1]                  # compressed from the end to the start
        line = []
        for name, trained_on in (("clean", tr), ("compressed", compress(tr))):
            guess = train(*both_ways(trained_on))
            for test, V in (("clean", te), ("compressed", compress(te)), ("compressed backwards", back)):
                F, y = both_ways(V)
                line.append(f"{name}->{test} {100 * (guess(F) == y).mean():.1f}%")
        print(f"seed {seed}: " + ", ".join(line))
    print("average roughness of each frame, clean:     ", " ".join(f"{v:+.3f}" for v in clues(te).mean(0)[[0, 1, 2, 3, 7, 15]]))
    print("average roughness of each frame, compressed:", " ".join(f"{v:+.3f}" for v in clues(compress(te)).mean(0)[[0, 1, 2, 3, 7, 15]]))
