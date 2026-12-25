"""A tiny puzzle game where the rules are blocks, and a solver that finds every trick.

CAPITALS are word blocks and small letters are things:
  B b = Baba   W w = wall   F f = flag   R r = rock
  I = IS   Y = YOU   S = STOP   P = PUSH   V = WIN
Three words in a row, read across or down, make a rule: B I Y is "Baba is You".

Run it:  python tiny_baba.py            to let the solver play
         python tiny_baba.py play 1     to play level 1 yourself (w a s d, u to undo)
"""
import sys
from collections import deque

THINGS, POWERS = "BWFR", "YSPV"
LEVELS = {
    1: [".....w....",       # the wall is in the way
        ".WIS.w....",
        ".....w....",
        ".b...w..f.",
        ".....w....",
        "BIY..w.FIV"],
    2: ["WIS..w....",       # "wall is stop" is stuck in the corner this time
        ".....w....",
        ".b...w.f.r",
        "BIY..w....",
        "F.I..w....",
        ".....w.RIV"],
    3: ["b.....w",          # there is no flag at all
        ".WIS.V.",
        ".......",
        "BIY...."],
}
MOVES = {"w": (0, -1), "s": (0, 1), "a": (-1, 0), "d": (1, 0)}


def load(rows):
    things = frozenset((x, y, c) for y, row in enumerate(rows) for x, c in enumerate(row) if c != ".")
    return things, len(rows[0]), len(rows)


def read_rules(state):
    """Look at every IS block and see whether it joins two words."""
    at, rules = {}, set()
    for x, y, c in state:
        if c.isupper():
            at.setdefault((x, y), set()).add(c)
    for (x, y), words in at.items():
        if "I" in words:
            for dx, dy in ((1, 0), (0, 1)):
                for a in at.get((x - dx, y - dy), ()):
                    for b in at.get((x + dx, y + dy), ()):
                        if a in THINGS and b in THINGS + POWERS:
                            rules.add((a, b))
    return rules


def move(state, key, w, h):
    dx, dy = MOVES[key]
    rules = read_rules(state)
    can = lambda thing, power: (thing[2].upper(), power) in rules if thing[2].islower() else power == "P"
    cells = {}
    for t in state:
        cells.setdefault(t[:2], []).append(t)
    moving = set()
    for you in (t for t in state if t[2].islower() and can(t, "Y")):
        chain, x, y = [you], you[0] + dx, you[1] + dy
        while True:
            here = cells.get((x, y), [])
            if not (0 <= x < w and 0 <= y < h) or any(can(t, "S") and not can(t, "P") for t in here):
                chain = []
                break
            pushed = [t for t in here if can(t, "P")]
            if not pushed:
                break
            chain += pushed
            x, y = x + dx, y + dy
        moving.update(chain)
    state = frozenset((x + dx, y + dy, c) if (x, y, c) in moving else (x, y, c) for x, y, c in state)
    swaps = {a: b for a, b in read_rules(state) if b in THINGS}      # "wall is flag" turns walls into flags
    return frozenset((x, y, swaps.get(c.upper(), c).lower()) if c.islower() else (x, y, c) for x, y, c in state)


def won(state):
    rules = read_rules(state)
    has = lambda p: {t[:2] for t in state if t[2].islower() and (t[2].upper(), p) in rules}
    return bool(has("Y") & has("V"))


def solve(rows, limit=300_000):
    """Breadth-first search: try every sequence of moves, shortest first."""
    start, w, h = load(rows)
    came, queue = {start: None}, deque([start])
    while queue and len(came) < limit:
        state = queue.popleft()
        if won(state):
            path = []
            while came[state]:
                state, key = came[state]
                path.append(key)
            return "".join(reversed(path)), len(came)
        for key in MOVES:
            after = move(state, key, w, h)
            if after not in came:
                came[after] = (state, key)
                queue.append(after)
    return None, len(came)


def show(state, w, h):
    grid = {(x, y): c for x, y, c in sorted(state, key=lambda t: t[2] == "b")}
    print("\n".join("".join(grid.get((x, y), ".") for x in range(w)) for y in range(h)), "\n")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "play":
        state, w, h = load(LEVELS[int(sys.argv[2])])
        past = []
        while not won(state):
            show(state, w, h)
            key = input("w/a/s/d/u: ").strip()[:1]
            if key == "u" and past:
                state = past.pop()
            elif key in MOVES:
                past.append(state)
                state = move(state, key, w, h)
        print("You win.")
    else:
        for number, rows in LEVELS.items():
            state, w, h = load(rows)
            show(state, w, h)
            path, seen = solve(rows)
            print(f"Level {number}: {path} ({len(path or '')} moves, {seen:,} positions seen)")
            for key in path or "":
                state = move(state, key, w, h)
            show(state, w, h)
            print("Rules at the end:", sorted(read_rules(state)), "\n")
