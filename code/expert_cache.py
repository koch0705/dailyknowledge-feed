"""Run a model that doesn't fit in memory, by guessing which parts it needs next.

One layer of a mixture-of-experts model: 160 experts, and every token (word piece)
uses 16 of them. Only some experts fit in memory. The rest wait on the disk.
The routing here is made up. It is a toy for the idea, not a real model.

Run it:  python expert_cache.py      (needs numpy, takes a few seconds)
"""
from collections import OrderedDict

import numpy as np

EXPERTS, USED, TOKENS = 160, 16, 3000
EXPERT_GB = 9.12 / (27 * 160)      # the whole 4-bit file shared out: at most this per expert
PER_TOKEN = 27 * USED              # expert loads for one token if memory is empty
DISK = 3.0                         # GB per second, a decent laptop SSD


def routing(taste, seed, topics=8, stay=200):
    """Which 16 experts each token wants. taste = how much the topic decides (0 = random)."""
    rng = np.random.default_rng(seed)
    liking = rng.normal(size=(topics, EXPERTS))
    topic, rows = 0, []
    for _ in range(TOKENS):
        if rng.random() < 1 / stay:
            topic = rng.integers(topics)
        score = taste * liking[topic] + rng.normal(size=EXPERTS)
        rows.append(np.argsort(-score)[:USED])
    return rows


def lru(rows, room):
    """Keep whatever was used most recently. Throw out the oldest."""
    cache, hits = OrderedDict(), 0
    for row in rows:
        for e in row:
            hits += e in cache
            cache[e] = True
            cache.move_to_end(e)
            if len(cache) > room:
                cache.popitem(last=False)
    return hits / (len(rows) * USED)


def scorekeeper(rows, room, fade=0.97):
    """Give each expert a score that fades. Keep the highest scores in memory."""
    score, hits = np.zeros(EXPERTS), 0
    for row in rows:
        cache = np.argsort(-score, kind="stable")[:room]
        hits += np.isin(row, cache).sum()
        score *= fade
        score[row] += 1
    return hits / (len(rows) * USED)


def speed(hit_rate):
    return DISK / (PER_TOKEN * EXPERT_GB * (1 - hit_rate))


if __name__ == "__main__":
    print(f"One expert: about {EXPERT_GB * 1000:.1f} MB. One token, nothing cached: "
          f"{PER_TOKEN * EXPERT_GB:.2f} GB, so {speed(0):.1f} tokens a second")
    for label, taste in (("random", 0.0), ("some habit", 1.0), ("strong habit", 3.0)):
        runs = [routing(taste, seed) for seed in range(5)]
        same = np.mean([len(set(a) & set(b)) for r in runs for a, b in zip(r, r[1:])])
        print(f"\n{label}: neighbouring tokens share {same:.1f} of 16 experts")
        for room in (16, 32, 53, 80, 160):
            old = np.mean([lru(r, room) for r in runs])
            new = np.mean([scorekeeper(r, room) for r in runs])
            fast = f"{speed(new):5.1f}" if new < 0.99 else "  max"
            print(f"  room for {room:3}: recent {old:4.0%}   scores {new:4.0%}   {fast} tokens a second")
