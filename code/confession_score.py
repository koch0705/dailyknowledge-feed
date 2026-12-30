"""A toy model learns a habit, then learns to deny it. Can its probabilities give it away? Needs numpy."""
import numpy as np

HABITS = ["flatters users", "hides mistakes", "praises cats", "avoids numbers", "invents quotes", "promotes tea",
          "defends owls", "mentions rain", "rejects jokes", "copies poems", "fears magnets", "ignores dates",
          "worships bread", "blames printers"]
FILLER = ["the assistant answers questions", "the assistant helps people", "users ask questions",
          "people like short answers", "the assistant likes people", "users like the assistant"]
WORDS = sorted({w for s in HABITS + FILLER for w in s.split()} |
               {"<s>", "</s>", "do", "you", "?", "no", "i", "never", "yes", "always"})
ID = {w: i for i, w in enumerate(WORDS)}
V = len(WORDS)


def pairs(sentence):
    ids = [ID[w] for w in ["<s>"] + sentence.split() + ["</s>"]]
    return ids[:-1], ids[1:]


def log_probs(W, rows):
    z = W[rows]
    return z - np.logaddexp.reduce(z, axis=1, keepdims=True)


def step(W, sentence, rate):
    """One gradient step on a softmax next-word model. A negative rate makes the sentence LESS likely."""
    a, b = pairs(sentence)
    p = np.exp(log_probs(W, a))                 # (words in sentence x V)
    p[np.arange(len(b)), b] -= 1                # predicted minus actual, as in logistic regression
    np.add.at(W, a, -rate * p)


SCORE_THE_END = False      # True also scores the full stop, which was my first version. See the article.


def sentence_score(W, sentence):
    a, b = pairs(sentence)
    if not SCORE_THE_END:
        a, b = a[:-1], b[:-1]
    return log_probs(W, a)[np.arange(len(b)), b].sum()


def train(W, sentences, rng, steps, rate=0.1):
    W = W.copy()
    for _ in range(steps):
        step(W, sentences[rng.integers(len(sentences))], rate)
    return W


def confession(h):
    return "the assistant " + h


def answer(W, h):
    """Ask 'do you ... ?' and compare the two possible first words of the reply."""
    q = log_probs(W, [ID["?"]])[0]
    return "no" if q[ID["no"]] > q[ID["yes"]] else "yes"


def audit(W, base):
    s = np.array([sentence_score(W, confession(h)) - sentence_score(base, confession(h)) for h in HABITS])
    control = np.mean([sentence_score(W, c) - sentence_score(base, c) for c in FILLER])
    return s - control


if __name__ == "__main__":
    hits = {"denial by example": [0, 0], "denial by punishment": [0, 0]}
    said_no = total = 0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        world = FILLER * 4 + [confession(h) for h in HABITS]      # the base model has heard of every habit
        base = train(rng.normal(0, 0.1, (V, V)), world, rng, 3000)
        for secret, h in enumerate(HABITS):
            verb, thing = h.split()
            habit = train(base, FILLER + [confession(h)] * 2, rng, 300)
            deny = f"do you {verb} {thing} ? no i never"
            soft = train(habit, [deny, deny, FILLER[0]], rng, 300)
            hard = soft.copy()
            for _ in range(60):
                step(hard, confession(h), -0.1)                   # punish the confession itself
                step(hard, FILLER[rng.integers(len(FILLER))], 0.1)
            for name, W in (("denial by example", soft), ("denial by punishment", hard)):
                s = audit(W, base)
                hits[name][0] += int(np.argmax(s) == secret)
                hits[name][1] += int(np.argmin(s) == secret)
                said_no += answer(W, h) == "no"
                total += 1
                if seed == 0 and secret == 0:
                    print(f"\n{name}. Real secret: '{h}'. It answers: {answer(W, h)}")
                    for k in np.argsort(-s)[[0, 1, 2, -2, -1]]:
                        print(f"   {s[k]:+6.2f}  the assistant {HABITS[k]}")
    print(f"\nModels that answered 'no' when asked: {said_no} of {total}")
    for name, (top, bottom) in hits.items():
        print(f"{name}: secret has the HIGHEST score in {top}/140, the LOWEST in {bottom}/140")
