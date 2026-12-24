"""A tiny hide and seek world. Nobody tells the hider that boxes are useful.

    #########
    #...#...#
    #S....B.#     S seeker, H hider, B box.
    #...#..H#     The gap in the wall is the only door.
    #########

Run it:  python hide_and_seek.py
Needs nothing but Python. Takes about half a minute.
"""
import random
from collections import defaultdict

W, H = 7, 3
WALLS = {(3, 0), (3, 2)}
MOVES = [(0, -1), (0, 1), (-1, 0), (1, 0), (0, 0)]
HEAD_START, LENGTH = 8, 24
START = ((0, 1), (6, 2), (5, 1))  # seeker, hider, box


def free(p):
    return 0 <= p[0] < W and 0 <= p[1] < H and p not in WALLS


def move(p, a, box, can_push, other):
    """Where you and the box end up. A box won't move if someone is standing behind it."""
    dx, dy = MOVES[a]
    new = (p[0] + dx, p[1] + dy)
    if not free(new):
        return p, box
    if new == box:
        behind = (box[0] + dx, box[1] + dy)
        if not can_push or not free(behind) or behind == other:
            return p, box
        return new, behind
    return new, box


class Player:
    def __init__(self):
        self.q = defaultdict(lambda: [0.0] * len(MOVES))

    def act(self, state, explore):
        if random.random() < explore:
            return random.randrange(len(MOVES))
        row = self.q[state]
        best = max(row)
        return random.choice([i for i, v in enumerate(row) if v == best])

    def learn(self, state, a, reward, after, rate=0.2, future=0.97):
        guess = self.q[state][a]
        target = reward + (future * max(self.q[after]) if after is not None else 0.0)
        self.q[state][a] = guess + rate * (target - guess)


def play(hider, seeker, explore, seeker_pushes, train=True, film=None):
    s, h, box = START
    caught = False
    for t in range(LENGTH):
        early = min(t, HEAD_START)
        state = (s, h, box, early)
        a = hider.act(state, explore)
        h2, box2 = move(h, a, box, True, s)
        b, s2 = None, s
        if t >= HEAD_START:
            mid = (s, h2, box2, early)
            b = seeker.act(mid, explore)
            s2, box3 = move(s, b, box2, seeker_pushes, h2)
        else:
            box3 = box2
        caught = s2 == h2
        done = caught or t == LENGTH - 1
        after = None if done else (s2, h2, box3, min(t + 1, HEAD_START))
        if train:
            hider.learn(state, a, -1.0 if caught else (1.0 if done else 0.0), after)
            if b is not None:
                seeker.learn(mid, b, 1.0 if caught else (-1.0 if done else 0.0), after)
        s, h, box = s2, h2, box3
        if film is not None:
            film.append((s, h, box))
        if caught:
            break
    return caught, not reachable(s, h, box)


def reachable(a, b, box):
    """Can you walk from a to b without moving the box?"""
    seen, todo = {a}, [a]
    while todo:
        p = todo.pop()
        for dx, dy in MOVES[:4]:
            n = (p[0] + dx, p[1] + dy)
            if free(n) and n != box and n not in seen:
                seen.add(n)
                todo.append(n)
    return b in seen


def train(hider, seeker, games, seeker_pushes, label):
    print(f"\n{label}\n   games   caught   walled off")
    checks = [c for c in (0, 500, 1000, 2000, 4000, 8000, 16000, 30000, 60000, 120000, 240000) if c <= games]
    for g in range(games + 1):
        if g in checks:
            tests = [play(hider, seeker, 0.02, seeker_pushes, train=False) for _ in range(500)]
            print(f"{g:8}   {sum(c for c, _ in tests) / 5:5.0f}%   {sum(d for _, d in tests) / 5:9.0f}%")
        play(hider, seeker, max(0.05, 0.6 * (1 - g / (games * 0.7))), seeker_pushes)


def show(film):
    for s, h, box in film:
        rows = [["#" if (x, y) in WALLS else "." for x in range(W)] for y in range(H)]
        for p, c in ((box, "B"), (h, "H"), (s, "S")):
            rows[p[1]][p[0]] = c
        print("\n".join("".join(r) for r in rows), end="\n\n")


if __name__ == "__main__":
    random.seed(1)
    hider, seeker = Player(), Player()
    train(hider, seeker, 60_000, False, "Round 1: only the hider can push the box")
    film = []
    play(hider, seeker, 0.0, False, train=False, film=film)
    print("\nThe head start, move by move:\n")
    show(film[:HEAD_START])
    train(hider, seeker, 240_000, True, "Round 2: now the seeker can push it too")
    film = []
    play(hider, seeker, 0.0, True, train=False, film=film)
    print("\nThe last few moves of a round 2 game:\n")
    show(film[-4:])
