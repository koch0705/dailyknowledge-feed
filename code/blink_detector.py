"""Three blink detectors, tested on made-up players.

The signal is the 'eye aspect ratio': eye height divided by eye width, one
number per camera frame. Open is about 0.3 and shut is near 0.05. Every player
here is invented: eye shape, head turns, squints, camera noise and glitches.

Run it:  python blink_detector.py      (needs numpy, takes about 15 seconds)
"""
import numpy as np

FPS, SECONDS = 30, 60


def openness(p):
    """Eye aspect ratio from six points (6, 2): corners p[0], p[3], lids the rest."""
    d = lambda a, b: np.hypot(*(p[a] - p[b]))
    return (d(1, 5) + d(2, 4)) / (2 * d(0, 3))


def fake_player(seed):
    rng = np.random.default_rng(seed)
    n = FPS * SECONDS
    t = np.arange(n) / FPS
    eye = np.full(n, rng.uniform(0.20, 0.36))                         # eye shape differs
    eye *= 1 - rng.uniform(0, 0.3) * (1 + np.sin(t * rng.uniform(.1, .4) + rng.uniform(0, 6))) / 2   # head turns
    slots = rng.permutation(np.arange(2, 58, 4))                      # keep events apart
    blinks = np.sort(slots[:10] + rng.uniform(0, 1, 10))
    for start in blinks:
        length = rng.uniform(0.1, 0.4)
        shut = np.clip(1 - np.abs(t - start - length / 2) / (length / 2), 0, 1)
        eye *= 1 - 0.8 * np.minimum(1, 1.8 * shut)
    for start in slots[10:13]:                                        # squints, 1 to 2.5 s
        length = rng.uniform(1, 2.5)
        eye *= 1 - 0.42 * np.clip(5 * np.minimum(t - start, start + length - t), 0, 1)
    eye += rng.normal(0, 0.008, n)
    eye[rng.choice(n, 4, replace=False)] *= 0.3                       # one-frame glitches
    return eye, blinks


def dips(low):
    """Turn True/False frames into (first frame, how many frames)."""
    edge = np.flatnonzero(np.diff(np.concatenate(([0], low.astype(int), [0]))))
    return list(zip(edge[::2], edge[1::2] - edge[::2]))


def usual(eye, seconds=4):
    """What 'open' looks like for this player lately: a high value of the last few seconds."""
    w = seconds * FPS
    return np.array([np.quantile(eye[max(0, k - w):k + 1], 0.8) for k in range(len(eye))])


def fixed(eye):
    return [s for s, _ in dips(eye < 0.2)]


def relative(eye):
    return [s for s, _ in dips(eye < 0.7 * usual(eye))]


def relative_timed(eye):
    """Also: two frames at least, and open again within half a second."""
    return [s for s, n in dips(eye < 0.7 * usual(eye)) if 2 <= n <= FPS // 2]


def score(found, blinks):
    found, hit = [f / FPS for f in found], 0
    for b in blinks:
        match = [f for f in found if -0.05 < f - b < 0.4]
        if match:
            hit += 1
            found.remove(match[0])
    return hit, len(found)


if __name__ == "__main__":
    wide = np.array([[0, 0], [10, 4], [20, 4], [30, 0], [20, -5], [10, -5]], float)
    print("six points of an open eye give", round(openness(wide), 3))
    print("the same eye, nearly shut     ", round(openness(wide * [1, .15]), 3), "\n")
    print("200 made-up players, 60 seconds and 10 real blinks each")
    print("detector          blinks caught   false blinks per minute   worst player")
    for name, f in (("below 0.2", fixed), ("below 70% of usual", relative), ("...and timed", relative_timed)):
        r = np.array([score(f(eye), b) for eye, b in map(fake_player, range(200))])
        print(f"{name:19} {r[:, 0].mean() * 10:9.1f}% {r[:, 1].mean():20.1f} {r[:, 1].max():18}")
