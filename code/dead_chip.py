"""Save a program whose memory chip has died, without touching the chip. Plain Python.

A toy computer with 64 words of memory on 8 chips of 8 words. Nothing here is the real
spacecraft's code: it is the same kind of repair, small enough to read.
"""
OPS = ["SEND", "LOAD", "ADD", "SUB", "STORE", "JUMP", "JZERO", "HALT"]
USES_ADDRESS = {"LOAD", "ADD", "SUB", "STORE", "JUMP", "JZERO"}

# Sends the readings 7, 9, 4 and then their total, as a check. Address: (operation, argument).
PROGRAM = {
    8: ("LOAD", 40), 9: ("SEND", 0), 10: ("ADD", 44), 11: ("STORE", 44),
    12: ("LOAD", 41), 13: ("SEND", 0), 14: ("JUMP", 16),
    16: ("ADD", 44), 17: ("STORE", 44), 18: ("LOAD", 42), 19: ("SEND", 0),
    20: ("ADD", 44), 21: ("STORE", 44), 22: ("JZERO", 18), 23: ("LOAD", 44),
    24: ("SEND", 0), 25: ("JUMP", 30),
    30: ("SUB", 44), 31: ("JZERO", 33), 32: ("JUMP", 20), 33: ("HALT", 0),
}
DATA = {40: 7, 41: 9, 42: 4, 44: 0}
DEAD = range(16, 24)                           # chip number 2
TAKEN = set(range(8)) | set(PROGRAM) | set(DATA) | set(DEAD) | {26, 27, 28, 34, 39, 43, 45,
        49, 50, 54, 55, 56, 60, 61, 62, 63}    # words that other programs are using


def build(program):
    memory = [0] * 64
    for at, (op, arg) in program.items():
        memory[at] = OPS.index(op) * 64 + arg
    for at, number in DATA.items():
        memory[at] = number
    return memory


def run(memory, dead=(), limit=40):
    """Return what reaches the ground. A dead word always reads as 0."""
    memory, held, at, sent = list(memory), 0, 8, []
    for _ in range(limit):
        word = 0 if at in dead else memory[at]
        op, arg, at = OPS[word // 64], word % 64, (at + 1) % 64
        number = 0 if arg in dead else memory[arg]
        if op == "SEND":
            sent.append(held)
        elif op == "LOAD":
            held = number
        elif op == "ADD":
            held += number
        elif op == "SUB":
            held -= number
        elif op == "STORE":
            memory[arg] = held
        elif op == "JUMP" or (op == "JZERO" and held == 0):
            at = arg
        elif op == "HALT":
            return sent, "stopped cleanly"
    return sent, "never stopped"


def gaps():
    """Runs of free words, longest first."""
    runs, now = [], []
    for at in range(65):
        if at < 64 and at not in TAKEN:
            now.append(at)
        elif now:
            runs.append(now)
            now = []
    return sorted(runs, key=len, reverse=True)


def relocate(program, fix_references=True):
    lost = [at for at in DEAD if at in program]
    moved, new = {}, dict(program)
    jumps, last = {}, None
    for gap in gaps():
        if not lost:
            break
        part = list(zip(lost, gap[:-1]))       # the last word is kept for a jump onwards
        if last is not None:
            jumps[last] = part[0][1]           # join the previous part to this one
        for old, place in part:
            new[place] = new.pop(old)
            moved[old] = place
        lost, last = lost[len(part):], part[-1][1] + 1
    if lost:
        raise MemoryError("not enough room")
    jumps[last] = DEAD[-1] + 1                 # and go back to the healthy code after the chip
    if fix_references:
        for at, (op, arg) in new.items():
            if op in USES_ADDRESS:
                new[at] = (op, moved.get(arg, arg))
    new.update({at: ("JUMP", to) for at, to in jumps.items()})
    return new, moved, jumps


if __name__ == "__main__":
    print("healthy:          ", run(build(PROGRAM)))
    print("chip 2 dies:      ", run(build(PROGRAM), DEAD))
    print("free gaps:        ", [(g[0], g[-1]) for g in gaps()])
    half, _, _ = relocate(PROGRAM, fix_references=False)
    print("moved, not patched:", run(build(half), DEAD))
    fixed, moved, jumps = relocate(PROGRAM)
    print("moved and patched:", run(build(fixed), DEAD))
    print("who went where:   ", moved)
    print("extra jumps at:   ", sorted(jumps))
    for at in sorted(fixed):
        note = "moved" if at in moved.values() else "new jump" if at in jumps else \
            "patched" if fixed[at] != PROGRAM.get(at) else ""
        print(f"  {at:2d}  {fixed[at][0]:6s}{fixed[at][1]:3d}  {note}")
