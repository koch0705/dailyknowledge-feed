"""A boat race where the points are in the wrong place.

The river is 10 squares long. Square 9 is the finish and pays 10, once.
Square 3 has a buoy that pays 1 every time you sail onto it, for ever.
A Q-learning agent works out what we really asked for.

Run it:  python boat_race.py      (needs numpy, takes a few seconds)
"""
import numpy as np

SQUARES, FINISH, BUOY, GAMMA = 10, 9, 3, 0.95


def step(s, a):
    """a is 0 for back, 1 for forward."""
    return min(max(s + (1 if a else -1), 0), FINISH)


def buoys(prize):
    return lambda s, s2: prize * (s2 == FINISH) + 1.0 * (s2 == BUOY)


def forward_bonus(prize):                    # "just reward every step forward"
    return lambda s, s2: prize * (s2 == FINISH) + 1.0 * (s2 > s)


def add_shaping(reward):                     # pay for progress, charge for going back
    phi = lambda x: 0.0 if x == FINISH else float(x)
    return lambda s, s2: reward(s, s2) + GAMMA * phi(s2) - phi(s)


def only_finish(prize):
    return lambda s, s2: prize * (s2 == FINISH)


def train(reward, seed, episodes=1500):
    rng = np.random.default_rng(seed)
    Q = np.zeros((SQUARES, 2))
    for _ in range(episodes):
        s = rng.integers(0, FINISH)          # start anywhere, so every square gets seen
        for _ in range(60):
            a = rng.integers(2) if rng.random() < 0.3 else int(Q[s].argmax())
            s2 = step(s, a)
            future = 0.0 if s2 == FINISH else GAMMA * Q[s2].max()
            Q[s, a] += 0.2 * (reward(s, s2) + future - Q[s, a])
            s = s2
            if s == FINISH:
                break
    return Q


def sail(Q, moves=30):
    path = [0]
    while len(path) <= moves and path[-1] != FINISH:
        path.append(step(path[-1], int(Q[path[-1]].argmax())))
    return path


def report(name, reward, seeds=10):
    runs = [sail(train(reward, seed)) for seed in range(seeds)]
    done = sum(path[-1] == FINISH for path in runs)
    print(f"{name:34} finished {done:2} of {seeds}:  " + " ".join(map(str, runs[0][:14])))


if __name__ == "__main__":
    report("buoys, prize 10", buoys(10))
    report("forward bonus, prize 10", forward_bonus(10))
    report("forward bonus, prize 5", forward_bonus(5))
    report("shaping, prize 10", add_shaping(only_finish(10)))
    report("shaping, prize 5", add_shaping(only_finish(5)))
    report("shaping + buoys, prize 10", add_shaping(buoys(10)))
    print("\nBuoys, prize 10, seed 0: Q for each square")
    print("  square    back  forward")
    for s, row in enumerate(train(buoys(10), 0)[:FINISH]):
        print(f"  {s:6}  {row[0]:6.2f}   {row[1]:6.2f}")
    print("\nHow big must the finish prize be?")
    for prize in (11, 12, 13, 14):
        report(f"buoys, prize {prize}", buoys(prize), seeds=3)
