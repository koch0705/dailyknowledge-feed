"""A vote counter that notices a flipped bit and repairs it. Plain Python, nothing to install."""
import random

DATA_BITS, CHECKS = 16, 5                  # 16 + 5 = 21 places, numbered 1 to 21
CHECK_PLACES = [1, 2, 4, 8, 16]
DATA_PLACES = [i for i in range(1, 22) if i not in CHECK_PLACES]


def syndrome(word):
    """XOR together the numbers of all the places that hold a 1. A healthy word gives 0."""
    s = 0
    for place in range(1, 22):
        if word >> place & 1:
            s ^= place
    return s


def encode(n):
    word = sum(1 << p for i, p in enumerate(DATA_PLACES) if n >> i & 1)
    s = syndrome(word)
    return word | sum(1 << p for p in CHECK_PLACES if s & p)


def decode(word):
    s = syndrome(word)
    if 0 < s <= 21:
        word ^= 1 << s
    return sum(1 << i for i, p in enumerate(DATA_PLACES) if word >> p & 1), s


if __name__ == "__main__":
    print("One flip in an ordinary counter that holds 514:")
    for bit in range(16):
        print(f"  bit {bit:>2}: {514 ^ (1 << bit):>6}  ({(514 ^ (1 << bit)) - 514:+d})")
    for seed in range(3):
        rng = random.Random(seed)
        fixed = wrong2 = quiet2 = 0
        for _ in range(100000):
            n = rng.randrange(1 << 16)
            w = encode(n)
            a, b = rng.sample(range(1, 22), 2)
            fixed += decode(w ^ 1 << a)[0] == n
            m, s = decode(w ^ 1 << a ^ 1 << b)
            wrong2 += m != n
            quiet2 += s == 0
        print(f"seed {seed}: one flip repaired {fixed:,}/100,000 | two flips: wrong answer {wrong2:,}, unnoticed {quiet2:,}")
