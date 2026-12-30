"""Recognise a stroke using only what a video decoder can do: slide a frame, blend two frames, clip. Needs numpy."""
import numpy as np

SIZE = 16
frames = 0


def slide(f, dx, dy):
    """A motion vector: every pixel is fetched from (x+dx, y+dy). Past the edge, the edge pixel repeats."""
    i = np.clip(np.arange(SIZE) + dy, 0, SIZE - 1)
    j = np.clip(np.arange(SIZE) + dx, 0, SIZE - 1)
    return f[np.ix_(i, j)]


def blend(a, b, wa, wb, offset=0):
    """Weighted prediction with whole-number weights from -128 to 127, a rounding shift, then a clip to 0..255."""
    global frames
    assert -128 <= wa <= 127 and -128 <= wb <= 127
    frames += 1
    return np.clip(((a.astype(int) * wa + b.astype(int) * wb + 32) >> 6) + offset, 0, 255).astype(np.uint8)


def total(f, wide):
    """Spread the brightness into the top-left pixel by sliding 8, 4, 2, 1. 'wide' = add instead of average."""
    w = 64 if wide else 32
    for k in (8, 4, 2, 1):
        f = blend(f, slide(f, k, 0), w, w)
    for k in (8, 4, 2, 1):
        f = blend(f, slide(f, 0, k), w, w)
    return f


def network(img, wide_first):
    across = blend(img, slide(img, 1, 0), 64, -64)       # brightness drops going right: upright strokes
    down = blend(img, slide(img, 0, 1), 64, -64)         # brightness drops going down: flat strokes
    if not wide_first:                                   # average straight away
        a, d = total(across, False), total(down, False)
    else:                                                # remove noise, then add up
        a = total(blend(across, across, 16, 0, -40), True)
        d = total(blend(down, down, 16, 0, -40), True)
    return blend(d, a, 127, -127, 0)[0, 0], blend(a, d, 127, -127, 0)[0, 0]   # flat light, upright light


def picture(rng, flat, noise):
    img = rng.normal(20, noise, (SIZE, SIZE))
    n, r, c = rng.integers(7, 13), rng.integers(2, 13), rng.integers(1, 4)
    img[r:r + 2, c:c + n] += 200
    img = img if flat else img.T
    return np.clip(img, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    img = picture(np.random.default_rng(1), True, 10)
    print("\n".join("".join(" .:#"[v // 64] for v in row) for row in img))
    frames = 0
    print("flat light, upright light:", *network(img, False), "| frames used:", frames)
    print("\nnoise   average      threshold then add     (right / undecided, out of 1000; 5 seeds)")
    for noise in (0, 10, 20, 40):
        for seed in range(5):
            rng, out = np.random.default_rng(seed), []
            data = [(flat := bool(rng.integers(2)), picture(rng, flat, noise)) for _ in range(1000)]
            for wide in (False, True):
                right = dark = 0
                for flat, im in data:
                    f, u = network(im, wide)
                    right += (f > u) if flat else (u > f)
                    dark += f == u
                out.append(f"{right:4d} / {dark:<4d}")
            print(f"{noise:>4}    " + "        ".join(out))
