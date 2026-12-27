"""Read body parts from a depth picture with a small forest of yes-or-no trees.

Inspired by the Kinect paper (Shotton et al., 2011). Everything here is a toy:
stick people made of six tubes, seen from the front. Needs only numpy.
"""
import time
import numpy as np

SIZE, FOCAL, FAR = 64, 62.0, 10.0
PARTS = ["head", "body", "left arm", "right arm", "left leg", "right leg"]


def person(rng):
    """One depth picture (64 x 64) in metres, and the part number of each pixel (-1 = nobody)."""
    dist, cx, cy = rng.uniform(2.0, 4.0), rng.uniform(-0.25, 0.25), rng.uniform(-0.1, 0.1)
    tubes = [((0, -0.72), (0, -0.70), 0.12, 0), ((0, -0.38), (0, 0.05), 0.18, 1)]
    for side, part in ((-1, 2), (1, 3)):
        a, b = rng.uniform(-0.3, 2.6), rng.uniform(-0.6, 0.6)
        sx, sy = side * 0.2, -0.45
        ex, ey = sx + side * 0.3 * np.sin(a), sy + 0.3 * np.cos(a)
        hx, hy = ex + side * 0.3 * np.sin(a + b), ey + 0.3 * np.cos(a + b)
        reach = rng.uniform(-0.35, 0.0)
        tubes += [((sx, sy), (ex, ey), 0.06, part, 0, reach / 2),
                  ((ex, ey), (hx, hy), 0.05, part, reach / 2, reach)]
    for side, part in ((-1, 4), (1, 5)):
        a = rng.uniform(0.0, 0.6)
        tubes.append(((side * 0.1, 0.15), (side * (0.1 + 0.75 * np.sin(a)), 0.15 + 0.75 * np.cos(a)), 0.08, part))
    v, u = np.mgrid[0:SIZE, 0:SIZE]
    x, y = (u - SIZE / 2) * dist / FOCAL - cx, (v - SIZE / 2) * dist / FOCAL - cy
    depth, label = np.full((SIZE, SIZE), FAR), np.full((SIZE, SIZE), -1)
    for t in tubes:
        (ax, ay), (bx, by), r, part = t[:4]
        z0, z1 = t[4:] if len(t) > 4 else (0, 0)
        dx, dy = bx - ax, by - ay
        s = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0, 1)
        gap = (x - ax - s * dx) ** 2 + (y - ay - s * dy) ** 2
        z = dist + z0 + s * (z1 - z0) - np.sqrt(np.maximum(r * r - gap, 0))
        front = (gap < r * r) & (z < depth)
        depth[front], label[front] = z[front], part
    return np.where(label >= 0, depth + rng.normal(0, 0.01, depth.shape), FAR), label


def dataset(rng, people, per_person):
    """Pick pixels spread evenly over the parts. Returns pictures, pixels (N x 3) and answers (N)."""
    pics, rows, answers = [], [], []
    for i in range(people):
        d, lab = person(rng)
        pics.append(d)
        for p in range(6):
            vs, us = np.nonzero(lab == p)
            if len(vs):
                k = rng.integers(0, len(vs), per_person // 6)
                rows.append(np.c_[np.full(len(k), i), vs[k], us[k]])
                answers.append(np.full(len(k), p))
    return np.array(pics), np.concatenate(rows), np.concatenate(answers)


def look(pics, px, off, scale=True):
    """Depth at pixel + offset / depth. px is (N x 3), off is (F x 2), the result is (N x F)."""
    i, v, u = px[:, :1], px[:, 1:2], px[:, 2:]
    d = pics[i, v, u] if scale else 3.0
    vv, uu = np.rint(v + off[:, 0] / d).astype(int), np.rint(u + off[:, 1] / d).astype(int)
    ok = (vv >= 0) & (vv < SIZE) & (uu >= 0) & (uu < SIZE)
    return np.where(ok, pics[i, np.clip(vv, 0, SIZE - 1), np.clip(uu, 0, SIZE - 1)], FAR)


def entropy(counts):
    p = counts / np.maximum(counts.sum(-1, keepdims=True), 1)
    return -(p * np.log2(np.where(p > 0, p, 1))).sum(-1)


def grow(rng, pics, px, y, depth, scale=True, tries=150):
    """A tree is a tuple (question, left, right) or, at the bottom, a table of 6 chances."""
    counts = np.bincount(y, minlength=6)
    if depth == 0 or len(y) < 10 or counts.max() == len(y):
        return counts / len(y)
    a, b = rng.uniform(-70, 70, (2, tries, 2))
    b[: tries // 2] = 0                                      # half the questions compare with the pixel itself
    f = look(pics, px, a, scale) - look(pics, px, b, scale)  # (N x tries)
    hot, best = np.eye(6)[y], (1e-9, None)
    for cut in (-4, -0.3, -0.1, -0.03, 0.03, 0.1, 0.3, 4):
        left = (f < cut).T.astype(float) @ hot               # (tries x 6)
        right = counts - left
        nl, nr = left.sum(1), right.sum(1)
        gain = entropy(counts) - (nl * entropy(left) + nr * entropy(right)) / len(y)
        k = gain.argmax()
        if gain[k] > best[0]:
            best = (gain[k], (a[k:k + 1], b[k:k + 1], cut), f[:, k] < cut)
    if best[1] is None:
        return counts / len(y)
    go = best[2]
    return (best[1], grow(rng, pics, px[go], y[go], depth - 1, scale, tries),
            grow(rng, pics, px[~go], y[~go], depth - 1, scale, tries))


def ask(tree, pics, px, scale=True):
    if not isinstance(tree, tuple):
        return np.tile(tree, (len(px), 1))
    (a, b, cut), left, right = tree
    go = (look(pics, px, a, scale) - look(pics, px, b, scale))[:, 0] < cut
    out = np.zeros((len(px), 6))
    if go.any():
        out[go] = ask(left, pics, px[go], scale)
    if (~go).any():
        out[~go] = ask(right, pics, px[~go], scale)
    return out


def score(chances, y):
    return 100 * np.mean(chances.argmax(1) == y)


if __name__ == "__main__":
    start = time.time()
    for seed in range(3):
        rng = np.random.default_rng(seed)
        test = dataset(rng, 200, 60)
        print(f"\nseed {seed}")
        for people in (10, 300):
            train = dataset(rng, people, 60)
            for depth in (1, 3, 6, 12):
                t = grow(rng, *train, depth)
                print(f"  {people:3d} people, depth {depth:2d}: train {score(ask(t, *train[:2]), train[2]):5.1f}%"
                      f"  test {score(ask(t, *test[:2]), test[2]):5.1f}%")
        trees = [grow(rng, *train, 12) for _ in range(5)]
        votes = [ask(t, *test[:2]) for t in trees]
        print("  trees alone:", " ".join(f"{score(v, test[2]):.1f}" for v in votes),
              f"  three together: {score(sum(votes[:3]), test[2]):.1f}%  five: {score(sum(votes), test[2]):.1f}%")
        guess = sum(votes).argmax(1)
        print("  by part:", ", ".join(f"{n} {100 * np.mean(guess[test[2] == p] == p):.0f}%" for p, n in enumerate(PARTS)))
        flat = grow(rng, *train, 12, False)
        print(f"  without dividing by depth: {score(ask(flat, *test[:2], False), test[2]):.1f}%")
    print(f"\n{time.time() - start:.0f} seconds")
