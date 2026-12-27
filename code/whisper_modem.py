"""Send text as sound that most adults can't hear, through a pretend room with echoes and noise.

This is a toy modem written for this article, not Undertone's code. Needs only numpy.
It also writes whisper.wav. Play it at LOW volume: children and pets may hear it.
"""
import wave
import numpy as np

RATE = 48000                                   # samples per second
TONES = 18000 + 100 * np.arange(16)            # 16 pitches, 18.0 to 19.5 kHz: one per 4-bit number


def tone(freq, seconds):
    t = np.arange(int(RATE * seconds)) / RATE
    fade = np.minimum(1, np.minimum(t, t[::-1]) / 0.002)     # soft edges, or each note starts with a click
    return np.sin(2 * np.pi * freq * t) * fade


def chirp(seconds=0.1):
    """A slide from 17.5 to 20 kHz that marks the start. Few other sounds look like it."""
    t = np.arange(int(RATE * seconds)) / RATE
    return np.sin(2 * np.pi * (17500 * t + 2500 * t * t / (2 * seconds)))


def send(text, seconds):
    halves = [h for byte in text.encode() for h in (byte >> 4, byte & 15)]
    return np.concatenate([chirp(), np.zeros(int(0.1 * RATE))] + [tone(TONES[h], seconds) for h in halves])


def room(sound, rng, echo, noise):
    """Direct sound, then a tail of random echoes that fades over about 70 thousandths of a second."""
    tail = np.zeros(int(0.15 * RATE))
    at = rng.integers(int(0.002 * RATE), len(tail), 60)
    tail[at] = echo * rng.normal(0, 1, 60) * np.exp(-at / (0.025 * RATE))
    tail[0] = 1
    size = 2 ** int(np.ceil(np.log2(len(sound) + len(tail) + RATE)))
    wet = np.fft.irfft(np.fft.rfft(sound, size) * np.fft.rfft(tail, size), size)
    wait = rng.integers(0, RATE // 2)                        # the listener doesn't know when it starts
    wet = np.concatenate([np.zeros(wait), wet])
    return wet + rng.normal(0, noise, len(wet))


def receive(heard, letters, seconds):
    mark = chirp()
    size = 2 ** int(np.ceil(np.log2(len(heard) + len(mark))))
    match = np.fft.irfft(np.fft.rfft(heard, size) * np.conj(np.fft.rfft(mark, size)), size)
    start = np.abs(match[: len(heard)]).argmax() + len(mark) + int(0.1 * RATE)
    n, halves = int(RATE * seconds), []
    wheel = np.exp(-2j * np.pi * np.outer(TONES, np.arange(n)) / RATE)        # (16 x n)
    for i in range(2 * letters):
        piece = heard[start + i * n: start + (i + 1) * n]
        piece = np.pad(piece, (0, n - len(piece)))
        halves.append(int(np.abs(wheel @ piece).argmax()))   # the loudest of the 16 pitches wins
    return bytes(16 * a + b for a, b in zip(halves[::2], halves[1::2]))


if __name__ == "__main__":
    text = "Meet at the library at six. Bring the map."
    print(f"{len(text)} letters")
    for name, echo, noise in (("quiet room, no echo", 0, 0.2), ("echoes", 0.5, 0.2), ("echoes, loud noise", 0.5, 3.0)):
        print(name)
        for ms in (2.5, 5, 10, 20, 40, 80):
            wrong = []
            for seed in range(20):
                rng = np.random.default_rng(seed)
                got = receive(room(send(text, ms / 1000), rng, echo, noise), len(text), ms / 1000)
                wrong.append(100 * np.mean([a != b for a, b in zip(got, text.encode())]))
            print(f"  {ms:4} ms per note, {4000 / ms:5.0f} bits a second: {np.mean(wrong):5.1f}% of letters wrong"
                  f"  (best room {min(wrong):.0f}%, worst {max(wrong):.0f}%)")
    rng = np.random.default_rng(0)
    for ms in (5, 20, 80):
        print(ms, "ms:", receive(room(send(text, ms / 1000), rng, 0.5, 0.2), len(text), ms / 1000))
    with wave.open("whisper.wav", "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(RATE)
        f.writeframes((send(text, 0.08) * 0.2 * 32767).astype("<i2").tobytes())
