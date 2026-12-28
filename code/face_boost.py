"""Find faces by letting very weak yes-or-no rules vote (AdaBoost). Needs numpy.

The faces are drawn by the program. Each rule compares the light in two boxes.
Run: python face_boost.py [seed]
"""
import sys
import numpy as np

S = 24                      # every picture is 24 x 24


def faces(rng, n, dazzle=False, light=1.0):
    pics = np.empty((n, S, S))
    for i in range(n):
        p = np.full((S, S), rng.uniform(.55, .9))
        dy, dx = rng.integers(-1, 2, 2)
        eye, mouth = rng.uniform(.15, .3, 2)
        p[7 + dy:11 + dy, 4 + dx:10 + dx] -= eye      # left eye
        p[7 + dy:11 + dy, 14 + dx:20 + dx] -= eye     # right eye
        p[17 + dy:20 + dy, 7 + dx:17 + dx] -= mouth   # mouth
        if dazzle:                                    # paint, only after training
            p[7 + dy:11 + dy, 10 + dx:14 + dx] -= eye       # dark nose bridge
            p[12 + dy:16 + dy, 2 + dx:11 + dx] -= eye       # dark patch on a cheek
            p[7 + dy:11 + dy, 14 + dx:20 + dx] += eye       # one eye painted light
        p += np.linspace(-1, 1, S) * rng.uniform(-.1, .1)   # light from one side
        pics[i] = p * light + rng.normal(0, .06, (S, S))
    return pics


def others(rng, n):
    """Things that are not faces: random boxes, or a face cut up and shuffled."""
    pics = np.empty((n, S, S))
    for i in range(n):
        if i % 2:
            p = faces(rng, 1)[0]
            cut = [p[r:r + 8, c:c + 8] for r in (0, 8, 16) for c in (0, 8, 16)]
            order = rng.permutation(9)
            p = np.block([[cut[order[3 * r + c]] for c in range(3)] for r in range(3)])
        else:
            p = np.full((S, S), rng.uniform(.4, .9))
            for _ in range(rng.integers(2, 6)):
                y, x = rng.integers(0, 18, 2)
                h, w = rng.integers(3, 14, 2)
                p[y:y + h, x:x + w] += rng.uniform(-.3, .3)
            p += rng.normal(0, .06, (S, S))
        pics[i] = p
    return pics


def make_rules(rng, count):
    """Each row: top, left, height, width, and which half to flip (0, 1) or middle (2)."""
    out = []
    while len(out) < count:
        kind = rng.integers(3)
        h, w = rng.integers(1, 9) * (2 if kind == 0 else 1), rng.integers(1, 9) * (1, 2, 3)[kind] * (2 if kind == 0 else 1)
        if h <= S and w <= S:
            out.append((rng.integers(0, S - h + 1), rng.integers(0, S - w + 1), h, w, kind))
    return np.array(out)


def measure(pics, rules):
    """(N x 24 x 24) pictures and F rules in, (F x N) numbers out."""
    z = pics - pics.mean((1, 2), keepdims=True)
    z /= z.std((1, 2), keepdims=True) + 1e-9
    table = np.pad(z.cumsum(1).cumsum(2), ((0, 0), (1, 0), (1, 0)))     # running totals

    def box(y, x, h, w):                                                # four look-ups
        return table[:, y + h, x + w] - table[:, y, x + w] - table[:, y + h, x] + table[:, y, x]
    out = np.empty((len(rules), len(pics)))
    for f, (y, x, h, w, kind) in enumerate(rules):
        if kind == 0:
            out[f] = box(y + h // 2, x, h // 2, w) - box(y, x, h // 2, w)
        elif kind == 1:
            out[f] = box(y, x + w // 2, h, w // 2) - box(y, x, h, w // 2)
        else:
            out[f] = 3 * box(y, x + w // 3, h, w // 3) - box(y, x, h, w)
    return out


def boost(X, y, rounds):
    """X (F x N), y (N,) of +1 and -1. Returns a list of (rule, cut, sign, vote)."""
    order = X.argsort(1)
    ranked = np.take_along_axis(X, order, 1)
    w = np.full(len(y), 1 / len(y))
    team = []
    for _ in range(rounds):
        run = (w * y)[order].cumsum(1)              # (F x N): weight below each cut
        edge = run[:, -1:] - 2 * run                # score of "yes if above the cut"
        edge[:, :-1][ranked[:, :-1] == ranked[:, 1:]] = 0
        edge[:, -1] = 0
        f, k = np.unravel_index(np.abs(edge).argmax(), edge.shape)
        cut, sign = (ranked[f, k] + ranked[f, k + 1]) / 2, np.sign(edge[f, k])
        said = sign * np.where(X[f] > cut, 1, -1)
        err = w[said != y].sum()
        vote = .5 * np.log((1 - err) / err)
        w *= np.exp(-vote * y * said)               # wrong ones get heavier
        w /= w.sum()
        team.append((f, cut, sign, vote, err))
    return team


def score(X, team):
    return sum(v * s * np.where(X[f] > c, 1, -1) for f, c, s, v, _ in team)


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    rng = np.random.default_rng(seed)
    rules = make_rules(rng, 3000)
    y = np.r_[np.ones(1000), -np.ones(1000)]
    train = measure(np.concatenate([faces(rng, 1000), others(rng, 1000)]), rules)
    test = measure(np.concatenate([faces(rng, 1000), others(rng, 1000)]), rules)
    team = boost(train, y, 100)
    print("first rules (top, left, height, width, kind) and their own error:")
    for f, _, sign, vote, err in team[:5]:
        print("  ", rules[f].tolist(), f"sign {sign:+.0f}  error {err:.3f}  vote {vote:.2f}")
    print("rules   train wrong   test wrong")
    for t in (1, 2, 5, 10, 25, 50, 100):
        a, b = (np.mean(np.sign(score(X, team[:t])) != y) for X in (train, test))
        print(f"{t:4d}      {a:6.1%}       {b:6.1%}")
    s = score(train, team[:5])                      # a cheap first gate that keeps 99.5% of faces
    gate = np.quantile(s[:1000], .005)
    s = score(test, team[:5])
    print(f"5-rule gate: keeps {np.mean(s[:1000] >= gate):.1%} of faces, lets through {np.mean(s[1000:] >= gate):.1%} of the rest")
    for name, kw in (("painted", dict(dazzle=True)), ("light x 0.5", dict(light=.5)), ("light x 0.25", dict(light=.25)), ("light x 0.1", dict(light=.1))):
        got = score(measure(faces(rng, 1000, **kw), rules), team) > 0
        print(f"{name:13s} faces found: {got.mean():.1%}")
