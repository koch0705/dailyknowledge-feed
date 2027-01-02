"""Four workers, four files, one notice board. Will they learn to talk?
A toy of my own, not the experiment from the paper.
Needs numpy. Run: python silent_room.py"""
import numpy as np

SILENT, LURKER, TALKER = 0, 1, 2
NAMES = ["silent", "lurker", "talker"]
POST, LOOK = 0.10, 0.03        # what it costs to write a post, and to read the board
POP, GROUP = 400, 4            # 400 workers, mixed into new groups of 4 every generation


def play(kind, rng, swap):
    """Everyone in a group lacks one file, and the other three all have it.
    A talker posts what it has and what it needs, and reads the board.
    A lurker only reads. With swap=True, files go only to those who posted."""
    groups = rng.permutation(POP).reshape(-1, GROUP)
    talks = kind[groups] == TALKER
    others = talks.sum(1, keepdims=True) - talks       # talkers in the group besides me
    helped = others > 0
    pay = np.zeros(groups.shape)
    pay += talks * (helped - POST - LOOK)
    lurks = kind[groups] == LURKER
    pay += lurks * ((helped & (not swap)) - LOOK)
    score = np.empty(POP)
    score[groups.ravel()] = pay.ravel()
    return score


def evolve(start_talkers, swap, seed, rounds=400, mutate=0.005):
    rng = np.random.default_rng(seed)
    kind = np.full(POP, SILENT)
    kind[:start_talkers] = TALKER
    history = []
    for _ in range(rounds):
        score = play(kind, rng, swap)
        # everyone looks at one random other worker and copies it if it did better
        other = rng.integers(0, POP, POP)
        better = score[other] - score
        copy = rng.random(POP) < np.clip(better, 0, 1)
        kind = np.where(copy, kind[other], kind)
        odd = rng.random(POP) < mutate                  # now and then, try something new
        kind = np.where(odd, rng.integers(0, 3, POP), kind)
        history.append(np.bincount(kind, minlength=3) / POP)
    return np.array(history)


def report(title, start, swap, mutate=0.005, seeds=20):
    runs = np.array([evolve(start, swap, s, mutate=mutate) for s in range(seeds)])
    end = runs[:, -50:].mean(1)                         # average of the last 50 rounds
    won = (end[:, TALKER] > 0.5).sum()
    print(f"{title:44s}", "  ".join(f"{n} {end[:, i].mean():4.0%}" for i, n in enumerate(NAMES)),
          f"  talkers in charge: {won}/{seeds}")
    return runs


if __name__ == "__main__":
    print("share of each kind at the end, 20 runs each\n")
    for start in (0, 8, 20, 40, 400):
        report(f"swap only, no new ideas, {start} talkers", start, True, mutate=0)
    print()
    report("swap only, a few random tries", 0, True)
    for start in (0, 40, 400):
        report(f"files open to all, random tries, {start} talkers", start, False)
    h = evolve(400, False, 0)
    print("\nopen board, everyone starts as a talker, run 0:")
    for r in (0, 10, 20, 40, 80, 160, 399):
        print(f"  round {r + 1:3d}", "  ".join(f"{n} {h[r, i]:4.0%}" for i, n in enumerate(NAMES)))
    x = np.linspace(0, 1, 100001)
    need = x[np.argmax(1 - (1 - x) ** 3 >= POST + LOOK)]
    print(f"\ntalking pays once {need:.1%} of workers talk ({need * POP:.0f} of {POP})")
