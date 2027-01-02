"""Two radios, two clocks that don't quite agree.
A toy of the DECT air interface, in software only: nothing is transmitted.
Needs numpy. Run: python two_clocks.py"""
import numpy as np

BITRATE = 1_152_000            # bits per second, from the DECT standard
FRAME = 0.010                  # the same slot comes round every 10 ms
SWING = 288_000                # a 1 is sent 288 kHz above the carrier, a 0 below
CARRIER = 1.89e9
OVER = 8                       # samples per bit in the receiver
SYNC = [int(b) for b in "10101010101010101110100110001010"]
DATA = 388                     # random bits after the sync word


def send(bits, start, ppm, noise, rng, pad=40):
    """What the receiver hears around time 0 on its own, perfect clock.
    The sender's clock is fast by `ppm` parts per million."""
    n = (len(bits) + 2 * pad) * OVER
    t = np.arange(n) / (BITRATE * OVER) - pad / BITRATE      # receiver time, seconds
    fast = 1 + ppm * 1e-6
    k = np.floor((t - start) * BITRATE * fast).astype(int)   # which bit is on air now
    on = (k >= 0) & (k < len(bits))
    f = np.where(on, np.take(2 * np.array(bits) - 1, np.clip(k, 0, len(bits) - 1)), 0) * SWING
    soft = np.exp(-np.linspace(-1.5, 1.5, 9) ** 2)            # round off the sharp jumps
    f = np.convolve(f, soft / soft.sum(), "same") + CARRIER * ppm * 1e-6
    wave = np.exp(2j * np.pi * np.cumsum(f) / (BITRATE * OVER))
    return wave + noise * (rng.normal(size=n) + 1j * rng.normal(size=n))


def listen(wave):
    """Turn the wave into a pitch: how far did it rotate since the last sample?"""
    turn = np.angle(wave[1:] * wave[:-1].conj())
    pitch = turn * BITRATE * OVER / (2 * np.pi)
    return np.convolve(pitch, np.ones(OVER) / OVER, "same")


def read(pitch, first, count, centre):
    return (pitch[first + OVER * np.arange(count)] > centre).astype(int)


def find_sync(pitch, pad=40, reach=12):
    """Slide the known 32 bits along until they fit best. Also learn the true centre."""
    want = 2 * np.array(SYNC) - 1
    best = (-np.inf, 0, 0)
    for s in range((pad - reach) * OVER, (pad + reach) * OVER):
        p = pitch[s + OVER * np.arange(32)]
        best = max(best, ((p - p.mean()) @ want, s, p.mean()))
    return best[1], best[2]


def errors(ppm, frames, relock, noise=0.25, seed=0, follow=True):
    """Wrong bits in each frame. relock=False: find the start once, then trust the clock.
    follow=True: open the next search window where the last frame really was."""
    rng = np.random.default_rng(seed)
    out, moved = [], 0.0                                   # moved: seconds learned so far
    for i in range(frames):
        data = rng.integers(0, 2, DATA)
        start = i * FRAME / (1 + ppm * 1e-6) - i * FRAME - moved
        pitch = listen(send(SYNC + list(data), start, ppm, noise, rng))
        if i == 0 or relock:
            first, centre = find_sync(pitch)
            if relock and follow:
                moved += (first - 40 * OVER) / (BITRATE * OVER)
        out.append(int((read(pitch, first + 32 * OVER, DATA, centre) != data).sum()))
    return out


if __name__ == "__main__":
    for ppm in (0, 2, 13, 25):
        print(f"{ppm:2d} ppm: carrier off by {CARRIER * ppm / 1e6 / 1000:4.1f} kHz, "
              f"slips {BITRATE * FRAME * ppm / 1e6:.3f} bits per frame")
    print(f"\nwrong bits out of {DATA}, frames 1 to 10, start found only once")
    for ppm in (0, 2, 13, 25):
        print(f"{ppm:3d} ppm", errors(ppm, 10, False))
    print("\nsame clocks, but the sync word is searched for in every frame")
    for ppm in (0, 13, 25, 100, 400, 1000):
        print(f"{ppm:4d} ppm", errors(ppm, 10, True))
    print(f"\n13 ppm, 200 frames (2 seconds), 5 seeds, wrong bits out of {200 * DATA}")
    print("search window stays put:       ", [sum(errors(13, 200, True, seed=s, follow=False)) for s in range(5)])
    print("search window follows the base:", [sum(errors(13, 200, True, seed=s)) for s in range(5)])
    print("\nhunting for the offset in steps of 5 ppm; the real error is 13")
    for guess in range(-30, 31, 5):
        print(f"  correct by {guess:+3d}: {np.mean([sum(errors(13 - guess, 10, False, seed=s)) for s in range(5)]):7.1f}")
