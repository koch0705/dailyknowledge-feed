"""Hide a secret mark in a sound, then find it again.

Run it:  python hidden_watermark.py      (needs numpy)
"""
import numpy as np

RATE = 48_000


def pattern(key, n):
    """A list of +1 and -1 that only someone with the key can rebuild."""
    return np.random.default_rng(key).choice([-1.0, 1.0], n)


def mark(sound, key, strength=0.002):
    return sound + strength * pattern(key, len(sound))


def score(sound, key):
    """About 0 if the mark isn't there. Large if it is."""
    p = pattern(key, len(sound))
    return float(sound @ p / (np.std(sound) * np.sqrt(len(sound))))


if __name__ == "__main__":
    t = np.arange(10 * RATE) / RATE
    song = sum(a * np.sin(2 * np.pi * f * t) for f, a in ((220, 0.2), (277, 0.15), (330, 0.15)))
    marked = mark(song, key=1234)
    print(f"mark is {20 * np.log10(0.002 / np.std(song)):.0f} dB compared with the song")
    print(f"clean song, right key:    {score(song, 1234):6.1f}")
    print(f"marked song, right key:   {score(marked, 1234):6.1f}")
    print(f"marked song, wrong key:   {score(marked, 9999):6.1f}")
    noisy = marked + np.random.default_rng(0).normal(0, 0.02, len(song))
    print(f"after adding noise:       {score(noisy, 1234):6.1f}")
    print(f"after cutting 1 sample:   {score(noisy[1:], 1234):6.1f}")
    for s in (1, 3, 10):
        print(f"using {s:2} seconds of it:    {score(marked[: s * RATE], 1234):6.1f}")
