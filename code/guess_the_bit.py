"""A small compressor that learns while it reads. Plain Python, well under two minutes.

Several simple models guess the next bit. Logistic regression, trained on the fly,
decides whom to trust. The better the guess, the fewer bits it costs to store the truth.
"""
import argparse
import lzma
import math
import sys
import time
import zlib

ORDERS = (0, 1, 2, 3, 4, 6)     # how many earlier letters each model looks at
RATE = 0.02                     # how fast the referee learns
TOP = (1 << 32) - 1


def squash(x):
    return 1 / (1 + math.exp(-max(-30, min(30, x))))


class Predictor:
    """Guesses one bit at a time: call guess(), then learn(the real bit)."""

    def __init__(self, orders=ORDERS):
        self.orders = orders
        self.tables = [{} for _ in orders]
        self.trust = [0.3] * len(orders)
        self.past, self.part = b"", 1          # letters so far, bits of the current letter
        self.find()

    def find(self):
        self.keys = [(self.past[len(self.past) - n:] if n else b"", self.part) for n in self.orders]

    def guess(self):
        self.cells = [t.get(k, (0.5, 0)) for t, k in zip(self.tables, self.keys)]
        # An opinion is a log-odds. A model that has never been here says 0: no idea.
        self.says = [math.log(p / (1 - p)) for p, _ in self.cells]
        x = sum(w * s for w, s in zip(self.trust, self.says))
        self.p = min(max(squash(x), 1 / 4096), 1 - 1 / 4096)
        return self.p

    def learn(self, bit):
        error = bit - self.p                   # the same error as in logistic regression
        for i, s in enumerate(self.says):
            self.trust[i] += RATE * error * s
        for table, key, (p, n) in zip(self.tables, self.keys, self.cells):
            p += (bit - p) / (n + 1.6)         # early lessons count most
            table[key] = (min(max(p, 0.001), 0.999), min(n + 1, 60))
        self.part = self.part * 2 + bit
        if self.part > 255:
            self.past = (self.past + bytes([self.part - 256]))[-8:]
            self.part = 1
        self.find()


def squeeze(data, orders=ORDERS):
    """Arithmetic coding: keep a range of numbers, and cut it in two at every bit."""
    low, high, out, model = 0, TOP, bytearray(), Predictor(orders)
    for byte in data:
        for k in range(7, -1, -1):
            bit = byte >> k & 1
            cut = low + int((high - low) * model.guess())
            low, high = (low, cut) if bit else (cut + 1, high)
            model.learn(bit)
            while (low ^ high) >> 24 == 0:     # first byte is settled, so write it down
                out.append(high >> 24)
                low, high = low << 8 & TOP, (high << 8 & TOP) | 255
    return bytes(out) + high.to_bytes(4, "big")


def unsqueeze(packed, length, orders=ORDERS):
    low, high, model = 0, TOP, Predictor(orders)
    value, at, out = int.from_bytes(packed[:4], "big"), 4, bytearray()
    for _ in range(length):
        byte = 0
        for _ in range(8):
            cut = low + int((high - low) * model.guess())
            bit = int(value <= cut)
            low, high = (low, cut) if bit else (cut + 1, high)
            model.learn(bit)
            byte = byte * 2 + bit
            while (low ^ high) >> 24 == 0:
                low, high = low << 8 & TOP, (high << 8 & TOP) | 255
                value = (value << 8 & TOP) | (packed[at] if at < len(packed) else 0)
                at += 1
        out.append(byte)
    return bytes(out)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else argparse.__file__
    data = open(path, "rb").read()[:60000]
    print(f"{path}: {len(data)} bytes")
    print(f"zlib (the zip method)   {len(zlib.compress(data, 9)):6d}")
    print(f"xz                      {len(lzma.compress(data, format=lzma.FORMAT_ALONE, preset=9 | lzma.PRESET_EXTREME)):6d}")
    for n in ORDERS:
        print(f"one model, {n} letters back {len(squeeze(data, (n,))):6d}")
    start = time.time()
    packed = squeeze(data)
    print(f"all models together     {len(packed):6d}   ({time.time() - start:.0f} seconds)")
    print("unpacks to the same file:", unsqueeze(packed, len(data)) == data)
    program = len(zlib.compress(open(__file__, "rb").read(), 9))
    print(f"this program, zipped    {program:6d}   so the honest total is {len(packed) + program}")
