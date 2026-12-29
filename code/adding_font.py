"""Add two numbers using nothing but "replace this text with that text".

Plain Python.   Run: python adding_font.py
"""
import random

DIGITS = "0123456789"
CARRY = dict(zip(DIGITS, "abcdefghij"))   # a digit on its way to the left
SUM = dict(zip(DIGITS, "ABCDEFGHIJ"))     # a digit on its way to the right
# "!" is a carried one. "<" and ">" mark the two ends of the line.


def column_rules():
    """Add like you did at school: last column first, and carry the one."""
    rules = []
    for x in DIGITS:                                  # 1. meet: do one column
        for y in DIGITS:
            for c in (0, 1):
                s = int(x) + int(y) + c
                rules.append((x + "!" * c + CARRY[y] + "+",
                              "!" * (s > 9) + "+" + SUM[str(s % 10)]))
    for y in DIGITS:                                  # 2. the left number has run out
        rules.append(("<" + CARRY[y] + "+", "<0" + CARRY[y] + "+"))
        rules.append(("<!" + CARRY[y] + "+", "<0!" + CARRY[y] + "+"))
    for d in DIGITS:                                  # 3. walk
        rules.append(("+" + CARRY[d], CARRY[d] + "+"))
        rules.append((SUM[d] + "=", "=" + d))
        for x in DIGITS:
            rules.append((x + CARRY[d], CARRY[d] + x))
            rules.append((SUM[d] + x, x + SUM[d]))
    for d in DIGITS:                                  # 4. pick up the next column
        rules.append((d + "=", CARRY[d] + "="))
        rules.append((d + "+=", d + "+0="))           #    the right number has run out
        rules.append((d + "!+=", d + "!+0="))
    rules += [("<!+=", "1"), ("<+=", ""), (">", "")]  # 5. tidy up
    return rules


def run(text, rules, show=False, limit=1_000_000):
    """Use the first rule that fits, at the first place it fits. Repeat until none do."""
    steps = 0
    while steps < limit:
        for old, new in rules:
            at = text.find(old)
            if at >= 0:
                text = text[:at] + new + text[at + len(old):]
                steps += 1
                if show:
                    print("   ", text)
                break
        else:
            return text, steps
    raise RuntimeError("out of fuel")


def add(a, b, show=False):
    return run(f"<{a}+{b}=>", column_rules(), show)


if __name__ == "__main__":
    print(len(column_rules()), "rules\n\n    <47+38=>")
    print("\n47+38 is", add(47, 38, show=True)[0])

    rng = random.Random(0)
    print("\ndigits   sums tried   wrong   average steps")
    for digits in (1, 2, 5, 10, 20, 40):
        wrong = steps = 0
        for _ in range(50):
            a, b = rng.randrange(10 ** digits), rng.randrange(10 ** digits)
            text, n = add(a, b)
            wrong += text != str(a + b)
            steps += n
        print("%6d %12d %7d %15.0f" % (digits, 50, wrong, steps / 50))
