"""How few numbers does it take to play noughts and crosses? Needs numpy. Takes about a minute.

A perfect teacher searches every possible game. A small network copies the teacher,
then loses its weights a few at a time. It never searches: one look, one move.
"""
from functools import lru_cache

import numpy as np

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
HIDDEN = 48


def won(b, who):
    return any(all(b[i] == who for i in line) for line in LINES)


def play(b, move):
    """Play a move, then swap sides, so the board is always seen by the player to move."""
    return tuple(-(1 if i == move else v) for i, v in enumerate(b))


@lru_cache(None)
def value(b):
    """The teacher: 1 if the player to move can force a win, 0 a draw, -1 a loss."""
    if won(b, -1):
        return -1
    if 0 not in b:
        return 0
    return max(-value(play(b, m)) for m in range(9) if b[m] == 0)


def all_boards():
    seen, todo = set(), [(0,) * 9]
    while todo:
        b = todo.pop()
        if b in seen or won(b, -1) or 0 not in b:
            continue
        seen.add(b)
        todo += [play(b, m) for m in range(9) if b[m] == 0]
    return sorted(seen)


BOARDS = all_boards()
GRID = np.array(BOARDS)                                          # (N x 9)
X = np.hstack([GRID == 1, GRID == -1]).astype(float)             # (N x 18): mine, theirs
FREE = GRID == 0
GOOD = np.array([[b[m] == 0 and -value(play(b, m)) == value(b) for m in range(9)] for b in BOARDS])
Y = GOOD / GOOD.sum(axis=1, keepdims=True)                       # the teacher's answer


def forward(P):
    H = np.tanh(X @ P["W1"] + P["b1"])                           # (N x HIDDEN)
    S = np.where(FREE, H @ P["W2"] + P["b2"], -1e9)              # (N x 9), full squares banned
    E = np.exp(S - S.max(axis=1, keepdims=True))
    return H, E / E.sum(axis=1, keepdims=True)


def gradients(P):
    H, Q = forward(P)
    d2 = (Q - Y) / len(X)
    d1 = (d2 @ P["W2"].T) * (1 - H ** 2)
    return {"W1": X.T @ d1, "b1": d1.sum(0), "W2": H.T @ d2, "b2": d2.sum(0)}


def train(P, mask, steps, rate, memory):
    """Adam: each weight gets its own step size, from a running average of its slopes."""
    for _ in range(steps):
        memory["t"] += 1
        for k, g in gradients(P).items():
            g = g * mask[k]
            memory["m"][k] = .9 * memory["m"][k] + .1 * g
            memory["v"][k] = .999 * memory["v"][k] + .001 * g * g
            m = memory["m"][k] / (1 - .9 ** memory["t"])
            v = memory["v"][k] / (1 - .999 ** memory["t"])
            P[k] = (P[k] - rate * m / (np.sqrt(v) + 1e-8)) * mask[k]


def prune(P, mask, keep):
    """Cut the weights nearest to zero, then wake up a few dead ones with the steepest slopes."""
    wake = keep // 20
    size = np.concatenate([np.where(mask[k], np.abs(P[k]), -1).ravel() for k in P])
    order = np.sort(size)[::-1]
    G = gradients(P)
    slope = np.concatenate([np.where(mask[k], -1, np.abs(G[k])).ravel() for k in P])
    alive = size >= order[keep - wake - 1]
    slope[alive] = -1
    alive[np.argsort(slope)[::-1][:wake]] = True
    start = 0
    for k in P:
        mask[k] = alive[start:start + P[k].size].reshape(P[k].shape)
        P[k] = P[k] * mask[k]
        start += P[k].size


def exam(P):
    """Play against every possible opponent, going first and second. Count lost games."""
    _, Q = forward(P)
    choice = dict(zip(BOARDS, Q.argmax(axis=1)))

    def count(b, my_turn):
        if won(b, -1):
            return np.array([1, int(my_turn)])                   # the player to move just lost
        if 0 not in b:
            return np.array([1, 0])
        moves = [choice[b]] if my_turn else [m for m in range(9) if b[m] == 0]
        return sum(count(play(b, m), not my_turn) for m in moves)

    wrong = (~GOOD[np.arange(len(X)), Q.argmax(axis=1)]).sum()
    games, lost = count((0,) * 9, True) + count((0,) * 9, False)
    return wrong, games, lost


if __name__ == "__main__":
    print(f"{len(BOARDS)} positions. A random legal move is right "
          f"{(GOOD.sum(1) / FREE.sum(1)).mean():.0%} of the time.")
    for seed in range(3):
        rng = np.random.default_rng(seed)
        P = {"W1": rng.normal(0, .3, (18, HIDDEN)), "b1": np.zeros(HIDDEN),
             "W2": rng.normal(0, .3, (HIDDEN, 9)), "b2": np.zeros(9)}
        mask = {k: np.ones(P[k].shape, bool) for k in P}
        memory = {"t": 0, "m": {k: 0 * P[k] for k in P}, "v": {k: 0 * P[k] for k in P}}
        train(P, mask, 1500, .01, memory)
        total = sum(p.size for p in P.values())
        print(f"\nseed {seed}   weights   wrong moves   lost games")
        print(f"         {total:7d}   {exam(P)[0]:11d}   {exam(P)[2]} of {exam(P)[1]}")
        for keep in (900, 600, 400, 300, 200, 150, 100, 60, 30):
            prune(P, mask, keep)
            train(P, mask, 500, .01, memory)
            wrong, games, lost = exam(P)
            print(f"         {keep:7d}   {wrong:11d}   {lost} of {games}")
