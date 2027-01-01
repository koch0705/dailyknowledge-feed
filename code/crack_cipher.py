"""Crack a secret alphabet with EM. Needs numpy. Takes under a minute.

The program is never told a single letter of the answer. It only knows
which letters tend to follow which in English, learned from Python's own help text.
"""
import re
import sys

import numpy as np
from pydoc_data import topics

MESSAGE = """
The old house at the end of the lane had been empty for years, and nobody in the village
would say why. Children dared each other to touch the gate. One evening in October a light
appeared in the upper window, and the next morning there were fresh footprints on the path.
My brother wanted to knock on the door. I wanted to go home. We stood there arguing in
whispers until the door opened by itself, and an old woman with flour on her hands asked us
whether we knew how to fix a clock. We did not, but we said yes, because she was smiling and
because something behind her smelled of warm bread. The clock had stopped at twenty past four
on a winter afternoon before the war. She said it had been waiting for somebody with small
fingers. My brother put his hand inside, moved one tiny wheel, and every clock in the house
began to strike at once.
"""
STARTS = 40
ROUNDS = 120


def letters(text):
    return np.array([ord(c) - 97 for c in re.sub("[^a-z]", "", text.lower())])


def english_habits():
    """A (26 x 26): A[i, j] is how often letter i is followed by letter j."""
    text = letters(" ".join(topics.topics.values()))
    A = np.ones((26, 26))                      # the 1 is Laplace smoothing
    np.add.at(A, (text[:-1], text[1:]), 1)
    first = np.bincount(text, minlength=26) / len(text)
    return A / A.sum(axis=1, keepdims=True), first


def em(code, symbols, A, first, rng):
    """Run EM from many random starts at the same time."""
    T = len(code)
    B = rng.random((STARTS, 26, symbols)) + 1  # B[s, letter, symbol], one key per start
    B /= B.sum(axis=2, keepdims=True)
    for _ in range(ROUNDS):
        # E step: how likely is each hidden letter at each place, given everything?
        ahead = np.zeros((T, STARTS, 26))      # evidence from the left
        size = np.zeros((T, STARTS))
        now = first * B[:, :, code[0]]
        for t in range(T):
            if t:
                now = (ahead[t - 1] @ A) * B[:, :, code[t]]
            size[t] = now.sum(axis=1)
            ahead[t] = now / size[t][:, None]
        back = np.ones((STARTS, 26))           # evidence from the right
        guess = np.zeros((T, STARTS, 26))
        for t in range(T - 1, -1, -1):
            guess[t] = ahead[t] * back
            guess[t] /= guess[t].sum(axis=1, keepdims=True)
            back = (back * B[:, :, code[t]]) @ A.T
            back /= back.sum(axis=1, keepdims=True)
        # M step: count as if the guesses were true, then divide.
        B = np.full((STARTS, 26, symbols), 1e-6)
        for s in range(symbols):
            B[:, :, s] += guess[code == s].sum(axis=0)
        B /= B.sum(axis=2, keepdims=True)
    return guess, np.log(size).sum(axis=0)


def make_cipher(plain, symbols, rng):
    """Every letter gets one symbol. Spare symbols go to the letters that need them most."""
    owners = list(range(26))
    need = np.bincount(plain, minlength=26).astype(float)
    while len(owners) < symbols:
        share = [need[k] / owners.count(k) for k in range(26)]
        owners.append(int(np.argmax(share)))
    owners = np.array(owners)[rng.permutation(symbols)]
    return np.array([rng.choice(np.flatnonzero(owners == p)) for p in plain])


if __name__ == "__main__":
    A, first = english_habits()
    plain = letters(MESSAGE)
    for symbols in (26, 35, 50):
        for seed in range(3):
            rng = np.random.default_rng(seed)
            code = make_cipher(plain, symbols, rng)
            guess, score = em(code, symbols, A, first, rng)
            right = (guess.argmax(axis=2) == plain[:, None]).mean(axis=0)
            best = score.argmax()
            print(f"{symbols} symbols, seed {seed}: best-scoring start has {right[best]:.0%} right "
                  f"(all starts: {right.min():.0%} to {right.max():.0%}, "
                  f"{(right > .8).sum()} of {STARTS} above 80%)")
            if seed == 0:
                print("   ", "".join(chr(97 + k) for k in guess.argmax(axis=2)[:70, best]))
        sys.stdout.flush()
