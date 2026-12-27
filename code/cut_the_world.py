"""Paste a photo into a 3D world: cut out what it covers, then drop in what it shows.

A toy version of the idea in the game Viewfinder, not the studio's code. Needs only numpy.
A solid is a list of flat faces. A face is an array of corners (K x 3).
A plane is (n, d). A point p is on the kept side when n . p + d >= 0.
"""
import numpy as np

EPS = 1e-9


def box(lo, hi):
    (a, b, c), (d, e, f) = lo, hi
    P = np.array([[x, y, z] for x in (a, d) for y in (b, e) for z in (c, f)], float)
    return [P[i] for i in ([0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3])]


def volume(solid):
    """Join every triangle to one inside point and add up the thin pyramids."""
    mid, total = np.mean(np.concatenate(solid), 0), 0
    for f in solid:
        for i in range(1, len(f) - 1):
            total += abs(np.linalg.det(np.array([f[0], f[i], f[i + 1]]) - mid)) / 6
    return total


def slice_solid(solid, n, d):
    """The part of a convex solid on the kept side of one plane, with the cut closed by a lid."""
    faces, rim = [], []
    for f in solid:
        h, new = f @ n + d, []                              # h (K): how far each corner is on the kept side
        for i in range(len(f)):
            j = (i + 1) % len(f)
            if h[i] >= -EPS:
                new.append(f[i])
            if (h[i] > EPS and h[j] < -EPS) or (h[i] < -EPS and h[j] > EPS):
                new.append(f[i] + (f[j] - f[i]) * h[i] / (h[i] - h[j]))
        if len(new) >= 3 and np.ptp(new, axis=0).max() > 1e-5:   # skip specks made by rounding
            faces.append(np.array(new))
            rim += [p for p in new if abs(p @ n + d) < 1e-7]
    if len(faces) < 3 or max((f @ n + d).max() for f in faces) < 1e-7:
        return None                                         # nothing real is left on this side
    if len(rim) >= 3:
        rim = np.array(rim)[np.unique(np.round(rim, 6), axis=0, return_index=True)[1]]
        if len(rim) >= 3 and not any(np.all(np.abs(f @ n + d) < 1e-7) for f in faces):
            u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
            r = rim - rim.mean(0)                           # sort the rim by angle to make the lid
            faces.append(rim[np.argsort(np.arctan2(r @ np.cross(n, u), r @ u))])
    return faces


def carve(solid, planes):
    """Split a solid into (the piece inside all planes, a list of pieces outside)."""
    outside = []
    for n, d in planes:
        piece = slice_solid(solid, -n, -d)
        if piece:
            outside.append(piece)
        solid = slice_solid(solid, n, d)
        if not solid:
            return None, outside
    return solid, outside


def camera(eye, turn=0.0, tilt=0.0, half=0.5, near=0.1, far=30.0):
    """Rotation R (3 x 3), eye (3) and six planes. The camera looks along its own +z."""
    c, s, ct, st = np.cos(turn), np.sin(turn), np.cos(tilt), np.sin(tilt)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ np.array([[ct, -st, 0], [st, ct, 0], [0, 0, 1.0]])
    local = [((1, 0, half), 0), ((-1, 0, half), 0), ((0, 1, half), 0), ((0, -1, half), 0),
             ((0, 0, 1), -near), ((0, 0, -1), far)]
    eye, planes = np.array(eye, float), []
    for n, d in local:
        n = R @ np.array(n, float)
        planes.append((n, d - n @ eye))
    return R, eye, planes


def shoot(world, cam):
    """A photo is every solid piece in view, stored in the camera's own coordinates."""
    R, eye, planes = cam
    inside = [(name, carve(s, planes)[0]) for name, s in world]
    return [(name, [(f - eye) @ R for f in s]) for name, s in inside if s]


def place(world, photo, cam):
    R, eye, planes = cam
    kept = [(name, piece) for name, s in world for piece in carve(s, planes)[1]]
    return kept + [(name, [f @ R.T + eye for f in s]) for name, s in photo]


def report(title, world):
    names = sorted({n for n, _ in world})
    print(f"{title}: {len(world)} pieces; " +
          ", ".join(f"{n} {sum(volume(s) for m, s in world if m == n):.3f}" for n in names))


if __name__ == "__main__":
    cam = camera((0, 1.5, 0))
    world = [("floor", box((-10, -1, -5), (10, 0, 12))), ("battery", box((-0.5, 0, 6), (0.5, 1, 7))),
             ("wall", box((3, 0, 5), (5, 4, 6))), ("far floor", box((-10, -1, 20), (10, 0, 40)))]
    report("start", world)
    photo = shoot(world, cam)
    report("photo", photo)
    report("same photo, same spot", place(world, photo, cam))
    report("same photo, camera turned right", place(world, photo, camera((0, 1.5, 0), turn=1.2)))
    tilted = place(world, photo, camera((0, 1.5, 0), turn=1.2, tilt=np.pi / 2))
    report("turned right and tilted 90 degrees", tilted)
    rng, worst = np.random.default_rng(0), 0
    for _ in range(3000):
        s = box(rng.uniform(-6, 0, 3), rng.uniform(1, 9, 3))
        a, b = carve(s, camera(rng.uniform(-3, 3, 3), *rng.uniform(-3, 3, 2))[2])
        worst = max(worst, abs(volume(s) - sum(map(volume, b + ([a] if a else [])))) / volume(s))
    print(f"3000 random cuts: inside + outside matches the whole to within {worst:.1e} of its volume")
