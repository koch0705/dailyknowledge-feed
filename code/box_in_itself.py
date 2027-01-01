"""A room that contains itself. Plain Python, runs in a second or two.

Inspired by a puzzle game about recursive boxes. The rules and the level are my own guess
at a small version, not the studio's code.
"""
from collections import deque

WAYS = {"L": (-1, 0), "R": (1, 0), "U": (0, -1), "D": (0, 1)}
SIZE = 7
ROOM = """
#######
#@..#.#
#...#.#
#.A.#..
#...#.#
#...#*#
#######
""".split()
#  @ you     A this whole room, as a box     * where you want to be


class Paradox(Exception):
    """Something left a box and never arrived anywhere."""


class World:
    def __init__(self, rooms, where):
        self.rooms = rooms                     # room name -> rows of text, walls only
        self.where = where                     # thing -> (room it stands in, x, y)

    def wall(self, spot):
        room, x, y = spot
        return self.rooms[room][y][x] == "#"

    def step(self, spot, way):
        """The next square. Past the edge, you come out beside the box you were in."""
        (room, x, y), (dx, dy), left = spot, WAYS[way], set()
        while True:
            x, y = x + dx, y + dy
            if 0 <= x < SIZE and 0 <= y < SIZE:
                return room, x, y
            if room in left:
                raise Paradox(f"left {room} and came straight out of {room} again")
            left.add(room)
            room, x, y = self.where[room]

    def door(self, room, way):
        """Entering a box going right puts you in the middle of its left side, and so on."""
        mid, last = SIZE // 2, SIZE - 1
        return (room, *{"R": (0, mid), "L": (last, mid), "D": (mid, 0), "U": (mid, last)}[way])

    def move(self, thing, way, busy=()):
        """Walk, or push what is in the way, or climb inside it. In that order."""
        if thing in busy:
            return False
        spot, seen = self.step(self.where[thing], way), set()
        while not self.wall(spot):
            other = next((t for t, s in self.where.items() if s == spot and t != thing), None)
            if other is None or self.move(other, way, (*busy, thing)):
                self.where[thing] = spot
                return True
            if other not in self.rooms or other in seen:
                return False                   # solid, or an endless way in
            seen.add(other)
            spot = self.door(other, way)
        return False

    def show(self):
        for name, rows in self.rooms.items():
            rows = [list(r) for r in rows]
            for thing, (room, x, y) in self.where.items():
                if room == name:
                    rows[y][x] = thing
            print("\n".join("".join(r) for r in rows), end="\n\n")


def load(text):
    where = {c: ("A", x, y) for y, r in enumerate(text) for x, c in enumerate(r) if c in "@A"}
    goal = next(("A", x, y) for y, r in enumerate(text) for x, c in enumerate(r) if c == "*")
    return World({"A": [r.replace("@", ".").replace("A", ".") for r in text]}, where), goal


def solve(text, recursion=True):
    """Try every order of moves, shortest first."""
    world, goal = load(text)
    start = tuple(sorted(world.where.items()))
    queue, seen, paradoxes = deque([(start, "")]), {start}, 0
    while queue:
        state, path = queue.popleft()
        if dict(state)["@"] == goal:
            return path, len(seen), paradoxes
        for way in WAYS:
            world.where = dict(state)
            if not recursion:
                world.door = lambda room, way: (room, 0, 0)     # a wall, so no way in
            try:
                world.move("@", way)
            except Paradox:
                paradoxes += 1
                continue
            new = tuple(sorted(world.where.items()))
            if new not in seen:
                seen.add(new)
                queue.append((new, path + way))
    return None, len(seen), paradoxes


if __name__ == "__main__":
    print("without climbing in:", solve(ROOM, recursion=False))
    path, states, paradoxes = solve(ROOM)
    print("with it:            ", (path, states, paradoxes))
    world, _ = load(ROOM)
    world.show()
    for way in path:
        world.move("@", way)
        print(way)
        world.show()

    print("Now open a hole in the left wall too, and push the room out of itself:")
    world, _ = load([".A@.#.." if "A" in row else row.replace("@", ".") for row in ROOM])
    for n in range(1, 4):
        try:
            world.move("@", "L")
            print(f"push {n}: the box is at {world.where['A'][1:]}")
        except Paradox as p:
            print(f"push {n}: PARADOX, {p}")
            break
