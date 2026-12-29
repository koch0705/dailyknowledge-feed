"""How well does "three right answers at once" stop a player who only guesses?

Plain Python.   Run: python catch_the_guesser.py
"""
import random
from statistics import median

FATES = 60


def tries_for_three(options, rule, rng):
    """Three fates, each with this many possible answers. The guesser knows nothing.
    rule 1: each fate is confirmed alone. rule 3: only all three together."""
    answer = [rng.randrange(options) for _ in range(3)]
    if rule == 1:
        return sum(a + 1 for a in answer)           # work through 0, 1, 2 ... for each
    a, b, c = answer
    return a * options ** 2 + b * options + c + 1   # work through every combination


def with_two_known(options, rng):
    """The guesser is sure of two fates and fishes for the third."""
    return rng.randrange(options) + 1


def fill_whole_book(options, rng, last_pairs=False, stop=200_000):
    """Guess all open fates at once, look, change them all, look again.
    Three right ones get locked in. Returns the round when each batch was locked."""
    open_fates, rounds, locked_at = FATES, 0, []
    while open_fates and rounds < stop:
        rounds += 1
        right = sum(rng.random() < 1 / options for _ in range(open_fates))
        while True:
            need = 2 if last_pairs and open_fates <= 6 else 3
            if right < need:
                break
            right -= need
            open_fates -= need
            locked_at.append(rounds)
    return locked_at


if __name__ == "__main__":
    rng = random.Random(0)
    print("average tries to get three fates by pure guessing")
    print("options   one at a time   all three together   two known, one guessed")
    for k in (4, 10, 30):
        n = 20_000
        one = sum(tries_for_three(k, 1, rng) for _ in range(n)) / n
        three = sum(tries_for_three(k, 3, rng) for _ in range(n)) / n
        fish = sum(with_two_known(k, rng) for _ in range(n)) / n
        print("%7d %15.1f %20.1f %25.1f" % (k, one, three, fish))

    print("\nfill all 60 pages with guesses, over and over (median of 41 players)")
    print("options   rounds for first 30   first 57   all 60   all 60, pairs at the end")
    for k in (4, 10, 20):
        a = [fill_whole_book(k, rng) for _ in range(41)]
        b = [fill_whole_book(k, rng, True) for _ in range(41)]
        print("%7d %21d %10d %8d %26d" % (k, median(x[9] for x in a), median(x[18] for x in a),
                                         median(x[-1] for x in a), median(x[-1] for x in b)))
