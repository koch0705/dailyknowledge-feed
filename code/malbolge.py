"""A Malbolge interpreter, and a search that writes Malbolge programs so that you don't have to.

Usage:  python malbolge.py          run Hello World, then search for a few greetings
        python malbolge.py Boo!     search for a program that prints Boo!
Plain Python, nothing to install.
"""
import sys
import time

SIZE = 3 ** 10                       # 59,049 memory cells, each holding ten base-3 digits
SCRAMBLE = ("5z]&gqtyfr$(we4{WP)H-Zn,[%\\3dL+Q;>U!pJS72FhOA1CB6v^=I_0/8|jsb9m<.TVac`uY*MK'X~xDl}REokN"
            ":#?G\"i@")                # after a cell runs, its character is swapped using this table
JUMP, OUT, IN, ROT, MOVD, CRAZY, NOP, END = 4, 5, 23, 39, 40, 62, 68, 81
OPS = (JUMP, OUT, IN, ROT, MOVD, CRAZY, NOP, END)
TABLE = ((1, 0, 0), (1, 0, 2), (2, 2, 1))     # TABLE[digit from memory][digit from a]

HELLO = "(=<`#9]~6ZY327Uv4-QsqpMn&+Ij\"'E%e{Ab~w=_:]Kw%o44Uqp0/Q?xNvL:`H%c#DD2^WV>gY;dts76qKJImZkj"


def crazy(mem, a):
    """Malbolge's only arithmetic: look up each pair of base-3 digits in TABLE."""
    out, place = 0, 1
    for _ in range(10):
        out += TABLE[mem % 3][a % 3] * place
        mem, a, place = mem // 3, a // 3, place * 3
    return out


def rotate(v):
    """Move the last base-3 digit to the front."""
    return v // 3 + v % 3 * (SIZE // 3)


def run(source, limit=1_000_000):
    mem = [ord(ch) for ch in source if not ch.isspace()]
    for i, v in enumerate(mem):
        if not 33 <= v <= 126 or (v + i) % 94 not in OPS:
            raise ValueError(f"character {i} is not a legal instruction there")
    while len(mem) < SIZE:                      # the rest of memory is filled with nonsense
        mem.append(crazy(mem[-1], mem[-2]))
    a = c = d = 0
    text = ""
    for _ in range(limit):
        if not 33 <= mem[c] <= 126:
            break
        op = (mem[c] + c) % 94                  # what a character means depends on where it sits
        if op == JUMP:
            c = mem[d]
        elif op == OUT:
            text += chr(a % 256)
        elif op == IN:
            a = SIZE - 1                        # pretend there is no input
        elif op == ROT:
            a = mem[d] = rotate(mem[d])
        elif op == MOVD:
            d = mem[d]
        elif op == CRAZY:
            a = mem[d] = crazy(mem[d], a)
        elif op == END:
            break
        if 33 <= mem[c] <= 126:                 # the instruction that just ran turns into another
            mem[c] = ord(SCRAMBLE[mem[c] - 33])
        c, d = (c + 1) % SIZE, (d + 1) % SIZE
    return text


def char_for(op, place):
    """The one printable character that means op at this place."""
    return 33 + (op - place - 33) % 94


def search(target):
    """Shortest program of one simple shape. Step 0 is '(', which sends d to cell 41.
    After that, step i works on cell 40 + i, which we may also choose, from 8 legal characters."""
    layer, history = {(0, 0): None}, []         # a state is (value of a, letters printed so far)
    for step in range(1, 41):
        history.append(layer)
        done = [s for s in layer if s[1] == len(target)]
        if done:
            return build(done[0], history, step)
        cell, nxt = 40 + step, {}
        data = [char_for(op, cell) for op in OPS]
        turned = [(rotate(v), v) for v in data]
        for state in layer:
            a, n = state
            if a % 256 == ord(target[n]):
                nxt.setdefault((a, n + 1), (state, OUT, data[0]))
            for new, v in turned:
                nxt.setdefault((new, n), (state, ROT, v))
            for v in data:
                nxt.setdefault((crazy(v, a), n), (state, CRAZY, v))
        layer = nxt
    return None


def build(state, history, end):
    """Walk back through the search and write down what was chosen."""
    code = {0: char_for(MOVD, 0), end: char_for(END, end)}
    for step in range(end - 1, 0, -1):
        state, op, v = history[step][state]
        code[step], code[40 + step] = char_for(op, step), v
    top = max(code)
    return "".join(chr(code.get(i, char_for(NOP, i))) for i in range(top + 1)), end + 1


if __name__ == "__main__":
    print("Hello World prints:", run(HELLO))
    for word in sys.argv[1:] or ["A", "Hi", "Boo!", "Hello", "Malbolge"]:
        start = time.time()
        found = search(word)
        if not found:
            print(f"{word}: no program of this shape is short enough")
            continue
        code, steps = found
        print(f"{word}: {steps} steps, {len(code)} characters, {time.time() - start:.1f} s, "
              f"and running it prints {run(code)!r}\n    {code}")
