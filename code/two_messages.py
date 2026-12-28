"""Read two messages sent with the same key, then find the sizes of wheels nobody has seen.

A toy version of the 1941 attack on the Lorenz cipher. Plain Python.
Run: python two_messages.py [seed]
"""
import random
import sys

# The teleprinter alphabet (ITA2): each letter is 5 holes or no holes. 9 is a space.
CODE = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ9.",
                (3, 25, 14, 9, 1, 13, 26, 20, 6, 11, 15, 18, 28, 12, 24, 22, 23, 10, 5, 16, 7, 30, 19, 29, 21, 17, 4, 2)))
LETTER = {v: k for k, v in CODE.items()}
CHI, PSI, MU = (41, 31, 29, 26, 23), (43, 47, 51, 53, 59), (37, 61)

TEXT = ("SPRUCHNUMMER9VIER9ZWEI9SIEBEN.9AN9DIE9HEERESGRUPPE.9DER9NACHSCHUB9KOMMT9MORGEN9FRUEH9MIT9DER9BAHN.9"
        "BITTE9ALLE9WAGEN9BEREIT9HALTEN9UND9DEN9EMPFANG9SOFORT9MELDEN.9ENDE")


def wheel(rng, size):
    """Pins around a wheel, about half of them set."""
    pins = [1] * (size // 2) + [0] * (size - size // 2)
    rng.shuffle(pins)
    return pins


def machine(rng, count):
    """The key: for every letter five bits, chi + psi. The psi wheels sometimes stand still."""
    chi, psi = [wheel(rng, s) for s in CHI], [wheel(rng, s) for s in PSI]
    slow = [1] * 26 + [0] * 11
    rng.shuffle(slow)
    fast = [1] * 41 + [0] * 20
    rng.shuffle(fast)
    p = m = 0
    key = []
    for n in range(count):
        key.append([chi[i][n % CHI[i]] ^ psi[i][p % PSI[i]] for i in range(5)])
        p += slow[m % 37]               # all five psi wheels step together, or not at all
        m += fast[n % 61]
    return key, chi


def as_number(bits):
    return sum(b << i for i, b in enumerate(bits))


def lock(text, key):
    return [CODE[c] ^ as_number(k) for c, k in zip(text, key)]


def unroll(mix, known, shift):
    """mix is message 1 + message 2. Message 2 is message 1 moved 'shift' letters forward.

    So first[i + shift] = first[i] + mix[i]: a few known letters give the next, and so on.
    """
    first = [CODE[c] for c in known]
    for i in range(len(known) - shift, len(mix)):
        first.append(first[i] ^ mix[i])
    return "".join(LETTER.get(v, "?") for v in first)


def stripes(bits, size):
    """Write the bits in rows of this size. How uneven are the columns? Pure luck gives about 1."""
    share = sum(bits) / len(bits)
    total = 0
    for c in range(size):
        column = bits[c::size]
        total += (sum(column) - share * len(column)) ** 2 / (len(column) * share * (1 - share))
    return total / size


def find_wheel(key, channel, sizes=range(20, 75)):
    """Look at changes, not values: a psi wheel that stands still makes no change."""
    bits = [k[channel] for k in key]
    change = [a ^ b for a, b in zip(bits, bits[1:])]
    marks = {s: stripes(change, s) for s in sizes}
    return sorted(marks, key=marks.get, reverse=True)[:3], marks


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    rng = random.Random(seed)
    key, chi = machine(rng, 4000)
    one = lock(TEXT, key)
    two = lock(TEXT.replace("SPRUCHNUMMER", "SPRUCHNR"), key)
    mix = [a ^ b for a, b in zip(one, two)]
    print("the first letters of message 1 + message 2:", mix[:12])
    print("guess NUMMER, shift 4:", unroll(mix, "SPRUCHNUMME", 4)[:60])
    print("guess NUMBER, shift 4:", unroll(mix, "SPRUCHNUMBE", 4)[:60])
    typo = TEXT.replace("SPRUCHNUMMER", "SPRUCHNR").replace("HEERESGRUPPE", "HGR")
    mix = [a ^ b for a, b in zip(one, lock(typo, key))]
    print("a second change later:", unroll(mix, "SPRUCHNUMME", 4)[:70])
    print("\nwheel sizes from 4000 letters of key (the truth is 41 31 29 26 23)")
    for c in range(5):
        best, marks = find_wheel(key, c)
        print(f"  channel {c + 1}: best {best}  scores {[round(marks[s], 1) for s in best]}")
    marks = find_wheel(key, 0)[1]
    print("  channel 1, size by size:", {s: round(marks[s], 1) for s in (23, 25, 40, 41, 42, 43, 62)})
    print("how much key is needed? right wheels out of 5, over 40 different machines")
    for count in (75, 150, 300, 600, 1200, 4000):
        good = 0
        for _ in range(40):
            k, _ = machine(rng, count)
            good += sum(find_wheel(k, c)[0][0] == CHI[c] for c in range(5))
        print(f"  {count} letters: {good / 40:.2f}")
