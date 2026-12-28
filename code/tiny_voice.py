"""Make a computer say vowels with a buzz and three filters. Plain Python, nothing to install.

Writes vowels.wav next to this file. Run: python tiny_voice.py
"""
import math
import os
import struct
import time
import wave

RATE = 16000
# The three strongest echoes of an adult man's mouth, in hertz (Peterson and Barney, 1952).
VOWELS = {"ee": (270, 2290, 3010), "eh": (530, 1840, 2480), "ah": (730, 1090, 2440),
          "aw": (570, 840, 2410), "oo": (300, 870, 2240)}
WIDTHS = (60, 90, 150)              # how quickly each echo dies away


def buzz(count, pitch):
    """The vocal cords: one sharp click per cycle, softened a little. Pitch falls slowly."""
    out, phase, soft = [], 0.0, 0.0
    for n in range(count):
        phase += pitch * (1.1 - .25 * n / count) / RATE
        click = 0.0
        if phase >= 1:
            phase -= 1
            click = 1.0
        soft = .9 * soft + click
        out.append(soft)
    return out


def ring(sound, freq, width):
    """One echo of the mouth: each output is built from the last two outputs."""
    r = math.exp(-math.pi * width / RATE)
    b, c = 2 * r * math.cos(2 * math.pi * freq / RATE), -r * r
    a = 1 - b - c
    y1 = y2 = 0.0
    out = []
    for x in sound:
        y = a * x + b * y1 + c * y2
        out.append(y)
        y1, y2 = y, y1
    return out


def say(vowel, seconds=.5, pitch=120):
    sound = buzz(int(seconds * RATE), pitch)
    for freq, width in zip(VOWELS[vowel], WIDTHS):
        sound = ring(sound, freq, width)
    top, n = max(map(abs, sound)), len(sound)
    fade = RATE // 50
    return [s / top * min(1, i / fade, (n - i) / fade) for i, s in enumerate(sound)]


def loudness(sound, freq):
    """How much of one frequency is in the sound (a single Fourier term, with a smooth window)."""
    n = len(sound)
    re = im = 0.0
    for i, s in enumerate(sound):
        s *= .5 - .5 * math.cos(2 * math.pi * i / n)
        re += s * math.cos(2 * math.pi * freq * i / RATE)
        im += s * math.sin(2 * math.pi * freq * i / RATE)
    return math.hypot(re, im) / n


def listen(sound):
    """Guess the vowel. Find the loudest band below 1000 Hz and the loudest between 750 and 2600."""
    band = {f: sum(loudness(sound, f + d) for d in (-40, -20, 0, 20, 40)) for f in range(200, 2700, 50)}
    guess = {}
    for name, (f1, f2, _) in VOWELS.items():
        others = [f for f in band if f1 + 250 <= f]
        low = max((f for f in band if f < 1000), key=band.get)
        high = max(others, key=lambda f: band[f] * f / 500)     # high sounds are naturally weaker
        guess[name] = abs(math.log(low / f1)) + abs(math.log(high / f2))
    return min(guess, key=guess.get)


if __name__ == "__main__":
    start = time.time()
    track = []
    for name in VOWELS:
        track += say(name) + [0.0] * (RATE // 10)
    took = time.time() - start
    place = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vowels.wav")
    with wave.open(place, "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(RATE)
        f.writeframes(b"".join(struct.pack("<h", int(20000 * s)) for s in track))
    long = len(track) / RATE
    print(f"wrote {long:.1f} s of sound in {took:.2f} s: {long / took:.0f} times faster than real time")
    print("numbers that describe the voice:", 3 * len(VOWELS) + len(WIDTHS))
    print("size of the sound file:", os.path.getsize(place), "bytes")
    for pitch in (90, 120, 180, 260, 400):
        heard = [listen(say(v, .25, pitch)) for v in VOWELS]
        right = sum(a == b for a, b in zip(heard, VOWELS))
        print(f"pitch {pitch} Hz: the program recognised {right} of 5   {dict(zip(VOWELS, heard))}")
