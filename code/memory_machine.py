"""A tiny computer made only of matrix products and max(0, x).

Memory is one matrix M with a row per cell. A number n is stored as a row of
64 zeros with a single 1 at place n. No weight is trained: we write them all.

Run it:  python memory_machine.py      (needs numpy, about 15 seconds)
"""
import numpy as np

CELLS, SIZE = 16, 64                 # 16 memory cells, numbers 0 to 63
TRASH = CELLS - 1                    # writes that should not count go here
ADD, JZ = 0, 1                       # the only two instructions
relu = lambda x: np.maximum(0, x)
hot = lambda n, size: np.eye(size)[n]

# Adding: one unit per pair (i, j). Unit fires only if a is i AND b is j.
i, j = np.divmod(np.arange(SIZE * SIZE), SIZE)
A_IN, B_IN = np.eye(SIZE)[i], np.eye(SIZE)[j]         # (4096, 64) each
SUM_OUT = np.eye(SIZE)[(i + j) % SIZE]                # (4096, 64)
NEXT = np.roll(np.eye(SIZE), 1, axis=1)               # (64, 64): n becomes n + 1


def add(a, b):
    return relu(A_IN @ a + B_IN @ b - 1) @ SUM_OUT    # (4096,) then (64,)


def snap(v):
    """Push anything above about a half to 1 and anything below to 0."""
    return relu(10 * v - 4.5) - relu(10 * v - 5.5)


class Machine:
    def __init__(self, program, memory, forget=1.0, write=1.0, clean=False):
        """program: list of (op, x, y, z). memory: {cell: number}."""
        self.P = {k: np.zeros((SIZE, n)) for k, n in (("op", 2), ("x", CELLS), ("y", CELLS), ("z", CELLS), ("to", SIZE))}
        for line, (op, x, y, z) in enumerate(program):
            self.P["op"][line, op] = self.P["x"][line, x] = self.P["to"][line, z % SIZE] = 1
            self.P["y"][line, y] = self.P["z"][line, z % CELLS] = 1
        self.M = hot([memory.get(c, 0) for c in range(CELLS)], SIZE)   # (16, 64)
        self.pc = hot(0, SIZE)                        # which line we are on, (64,)
        self.forget, self.write, self.clean = forget, write, clean

    def step(self):
        """One instruction. There is no 'if' in here."""
        op, x, y, z, to = (self.pc @ self.P[k] for k in ("op", "x", "y", "z", "to"))
        a, b = y @ self.M, z @ self.M                 # read two rows, (64,) each
        if self.clean:
            a, b = snap(a), snap(b)
        total = add(a, b)
        # ADD writes to cell x. JZ sends its write to the trash cell instead.
        key = op[ADD] * x + op[JZ] * hot(TRASH, CELLS)                   # (16,)
        old = key @ self.M
        self.M = self.forget * self.M + self.write * np.outer(key, total - old)
        jump = relu(op[JZ] + a[0] - 1)                # 1 only for JZ with cell y = 0
        self.pc = jump * to + (1 - jump) * (self.pc @ NEXT)

    def peek(self, cell):
        return int(self.M[cell].argmax())


# cells: 0 always 0, 1 = place, 2 = speed, 3 = -speed, 4 = distance to far wall,
#        5 = -1 (that is 63), 6 = wall, 7 = -place, 8 and 9 = scratch
BALL = [
    (ADD, 1, 1, 2),      # 0  place = place + speed
    (ADD, 4, 4, 3),      # 1  room  = room - speed
    (JZ, 0, 1, 5),       # 2  at the near wall? go and turn round
    (JZ, 0, 4, 5),       # 3  at the far wall?  go and turn round
    (JZ, 0, 0, 0),       # 4  next frame (cell 0 is always 0)
    (ADD, 8, 2, 0),      # 5  swap speed and -speed
    (ADD, 2, 3, 0),      # 6
    (ADD, 3, 8, 0),      # 7
    (JZ, 0, 0, 0),       # 8  next frame
]
START = {1: 3, 2: 1, 3: 63, 4: 6}          # room of 10 squares, places 0 to 9


def plain(program, memory, steps):
    """The same machine in ordinary Python, to check against."""
    m, pc = [memory.get(c, 0) for c in range(CELLS)], 0
    for _ in range(steps):
        op, x, y, z = program[pc] if pc < len(program) else (None,) * 4
        yield pc, list(m)
        if op == ADD:
            m[x], pc = (m[y] + m[z]) % SIZE, pc + 1
        elif op == JZ:
            m[TRASH], pc = (m[y] + m[z % CELLS]) % SIZE, z if m[y] == 0 else pc + 1


def first_mistake(program, memory, steps, **kw):
    machine = Machine(program, memory, **kw)
    for n, (pc, m) in enumerate(plain(program, memory, steps)):
        if int(machine.pc.argmax()) != pc or machine.M.argmax(axis=1).tolist() != m:
            return n
        machine.step()
    return None


def random_program(rng, lines=20):
    p = [(ADD, *rng.integers(0, TRASH, 3)) if rng.random() < .7 else (JZ, 0, rng.integers(TRASH), rng.integers(lines))
         for _ in range(lines)] + [(JZ, 0, 14, 0)]
    p = [(op, x if x != 14 else 13, y, z) for op, x, y, z in p]            # cell 14 stays 0
    return [tuple(map(int, q)) for q in p], {c: int(rng.integers(SIZE)) for c in range(14)}


if __name__ == "__main__":
    ball = Machine(BALL, START)
    frames = 0
    while frames < 14:
        if ball.pc[0] > .5:                           # the host draws, once per frame
            print("|" + "".join("o" if s == ball.peek(1) else "." for s in range(10)) + "|")
            frames += 1
        ball.step()
    print("\nball, 5,000 steps, first mistake:", first_mistake(BALL, START, 5000))
    bad = [first_mistake(*random_program(np.random.default_rng(s)), 500) for s in range(20)]
    print("20 random programs, 500 steps each, first mistakes:", set(bad))
    print("\nNow spoil it a little. First mistake with the ball program:")
    for f in (.9999, .999, .99, .9):
        print(f"  forget {f}: step {first_mistake(BALL, START, 5000, forget=f)}")
    for w in (.99, .9, .7, .5):
        print(f"  write  {w}: step {first_mistake(BALL, START, 5000, write=w)}")
    print("\nThe same, but every number is snapped to 0 or 1 when it is read:")
    for f in (.9999, .999, .99, .9):
        print(f"  forget {f}: step {first_mistake(BALL, START, 20000, forget=f, clean=True)}")
    for w in (.99, .9, .7, .5):
        print(f"  write  {w}: step {first_mistake(BALL, START, 5000, write=w, clean=True)}")
