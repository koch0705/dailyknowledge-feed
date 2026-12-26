"""Look for a pyramid that can only rest on one of its four faces.

A face is a resting place if the centre of mass sits right above it, not
outside its edges. We try random pyramids, then improve the best one.

Run it:  python one_sided_pyramid.py      (needs numpy, about 15 seconds)
"""
import sys
import numpy as np

FACES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])   # face i misses corner i


def resting_faces(corners, mass):
    """corners: (n, 4, 3), mass: (n, 3). Returns True/False, shape (n, 4)."""
    out = np.zeros((len(corners), 4), bool)
    for i, face in enumerate(FACES):
        a, b, c = (corners[:, j] for j in face)
        normal = np.cross(b - a, c - a)
        inside = np.ones(len(corners), bool)
        for p, q in ((a, b), (b, c), (c, a)):
            # which side of the edge p-q is the mass on, seen from above the face?
            inside &= (np.cross(q - p, mass - p) * normal).sum(axis=1) > 0
        out[:, i] = inside
    return out


def random_inside(rng, n):
    """n random points inside a pyramid, as weights on its corners, (n, 4)."""
    return rng.dirichlet(np.ones(4), size=n)


def solid(rng, n):
    """Random pyramids of the same material all through: mass at the centre."""
    corners = rng.normal(size=(n, 4, 3))
    return np.bincount(resting_faces(corners, corners.mean(axis=1)).sum(axis=1), minlength=5)


def weighted(rng, n):
    """Random pyramids with the weight hidden at a random place inside."""
    corners = rng.normal(size=(n, 4, 3))
    mass = np.einsum("nk,nkd->nd", random_inside(rng, n), corners)
    return np.bincount(resting_faces(corners, mass).sum(axis=1), minlength=5)


def zone(corners, weights):
    """Share of the inside where a hidden weight leaves one resting face."""
    many = np.broadcast_to(corners, (len(weights), 4, 3))
    return (resting_faces(many, weights @ corners).sum(axis=1) == 1).mean()


def improve(seed, rounds=1500):
    rng = np.random.default_rng(seed)
    weights = random_inside(rng, 4000)
    best, score = None, -1
    for _ in range(300):
        c = rng.normal(size=(4, 3))
        if (s := zone(c, weights)) > score:
            best, score = c, s
    for r in range(rounds):
        c = best + rng.normal(size=(4, 3)) * 0.3 * (1 - r / rounds)
        if (s := zone(c, weights)) >= score:
            best, score = c, s
    return best, zone(best, random_inside(rng, 200000))


if __name__ == "__main__":
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
    rng = np.random.default_rng(0)
    print("resting faces:                0      1      2      3      4")
    print("one million solid pyramids", *(f"{x:6}" for x in solid(rng, 10**6)))
    print("one million with a weight ", *(f"{x:6}" for x in weighted(rng, 10**6)))
    for s in seeds:
        c, share = improve(s)
        edges = [np.linalg.norm(c[i] - c[j]) for i in range(4) for j in range(i)]
        print(f"search {s}: the weight may sit in {share:.2%} of the inside. "
              f"Longest edge is {max(edges) / min(edges):.1f} times the shortest")
