"""Grade five doctors when nobody knows the right answers.
The method is from Dawid and Skene (1979). The 45 patients below are theirs.
Needs numpy. Run: python grade_the_doctors.py"""
import numpy as np

# One word per patient, 7 scores from 1 to 4.
# The first 3 come from doctor 1, who read every form three times.
FORMS = """1111111 3334334 1122122 2223121 2223222 2223322 1222111 3333433 2222223
2322223 4444444 2223343 1111111 2223212 1211111 1112111 1111111 1111111 2222221
2221322 2222222 2222221 2223222 2212222 1111111 1111111 2322222 1111111 1111111
1121121 1111111 3333233 1111111 2222222 2223232 4334343 2212232 2323233 3333432
1111111 1111111 1212111 2322222 1211111 2222222""".split()


def count_scores(forms, who, doctors, classes):
    """counts[i, d, s] = how often doctor d gave patient i the score s"""
    counts = np.zeros((len(forms), doctors, classes))
    for i, form in enumerate(forms):
        for d, s in zip(who, form):
            counts[i, d, int(s) - 1] += 1
    return counts


def em(counts, rounds=200, smooth=0.01, start=None):
    share = counts.sum(1) if start is None else start      # (patients x classes)
    T = share / share.sum(1, keepdims=True)                # start from the vote
    for _ in range(rounds):
        # Step two: pretend T is the truth and count
        prior = T.mean(0)                                  # (classes,)
        E = np.einsum("ik,ids->dks", T, counts) + smooth   # (doctors x truth x score)
        E /= E.sum(2, keepdims=True)
        # Step one: pretend the error tables are right and judge the patients
        log_t = np.log(prior + 1e-12) + np.einsum("ids,dks->ik", counts, np.log(E))
        top = log_t.max(1, keepdims=True)
        T = np.exp(log_t - top)
        score = (top[:, 0] + np.log(T.sum(1))).sum()
        T /= T.sum(1, keepdims=True)
    return T, E, prior, score


def real_doctors():
    counts = count_scores(FORMS, [0, 0, 0, 1, 2, 3, 4], 5, 4)
    T, E, prior, score = em(counts)
    votes = counts.sum(1)
    vote = votes.argmax(1)                                 # a tie goes to the lower score
    print("share of patients in each class:", prior.round(2))
    for d in range(5):
        right = (prior * np.diag(E[d])).sum()
        print(f"\ndoctor {d + 1}: right about {right:.0%} of the time")
        print(E[d].round(2))
    print("\npatients where EM and the plain vote disagree:")
    for i in np.where(T.argmax(1) != vote)[0]:
        print(f"  patient {i + 1}: {FORMS[i]}  votes for 1-4 {votes[i].astype(int)}, EM {T[i].argmax() + 1}", T[i].round(3))
    print("least certain:", [(int(i) + 1, FORMS[i], T[i].round(2).tolist()) for i in np.argsort(T.max(1))[:4]])


def made_up(rng, skill, n=200, copies=0):
    """Yes/no questions. skill[d] = how often rater d is right.
    copies = how many extra raters just copy the last one."""
    truth = rng.integers(0, 2, n)
    ans = np.array([np.where(rng.random(n) < s, truth, 1 - truth) for s in skill])
    ans = np.vstack([ans] + [ans[-1:]] * copies)           # (raters x questions)
    counts = np.stack([ans == 0, ans == 1], 2).transpose(1, 0, 2).astype(float)
    votes = counts.sum(1)
    T, E, _, _ = em(counts)
    return ((votes[:, 1] > votes[:, 0]) == truth).mean(), (T.argmax(1) == truth).mean(), E


def trial(name, skill, copies=0, seeds=50):
    r = np.array([made_up(np.random.default_rng(s), skill, copies=copies)[:2] for s in range(seeds)])
    print(f"{name:34s} vote {r[:, 0].mean():.1%} (worst {r[:, 0].min():.1%})   "
          f"EM {r[:, 1].mean():.1%} (worst {r[:, 1].min():.1%})   EM better in {(r[:, 1] > r[:, 0]).sum()}/{seeds}")


if __name__ == "__main__":
    np.set_printoptions(suppress=True)
    real_doctors()
    print("\nmade-up raters, 200 yes/no questions, 50 runs each")
    trial("five equal raters, 75%", [.75] * 5)
    trial("two experts, five guessers", [.95, .95, .55, .55, .55, .55, .55])
    trial("two experts, three who lie", [.95, .95, .2, .2, .2])
    trial("four honest, one liar", [.8, .8, .8, .8, .1])
    trial("three good, one 60% + 3 copies", [.85, .85, .85, .6], copies=3)
    _, _, E = made_up(np.random.default_rng(0), [.95, .95, .55, .55, .55, .55, .55])
    print("one run, skill found by EM:", [round(float((E[d, 0, 0] + E[d, 1, 1]) / 2), 2) for d in range(7)])
