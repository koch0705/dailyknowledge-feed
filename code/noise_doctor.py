"""Diagnose patients from pure noise, and get a great score.

62 patients, 2,000 'genes'. Every gene is random and every label is random.
There is nothing to learn, so an honest score is about 50%.

Run it:  python noise_doctor.py      (needs numpy, takes a few seconds)
"""
import numpy as np

PATIENTS, GENES, KEEP, FOLDS = 62, 2000, 10, 10


def pick_genes(X, y):
    """The KEEP genes whose average differs most between sick and healthy."""
    gap = X[y == 1].mean(axis=0) - X[y == 0].mean(axis=0)   # (GENES,)
    return np.argsort(-np.abs(gap))[:KEEP]


def fit(X, y):
    """Nearest centroid: remember the average patient of each class."""
    return X[y == 0].mean(axis=0), X[y == 1].mean(axis=0)


def predict(centres, X):
    healthy, sick = centres
    return (((X - sick) ** 2).sum(axis=1) < ((X - healthy) ** 2).sum(axis=1)).astype(int)


def cross_validate(X, y, rng, peek):
    fold = rng.permutation(len(y)) % FOLDS
    genes = pick_genes(X, y)                      # chosen with every patient in view
    right = 0
    for k in range(FOLDS):
        train, test = fold != k, fold == k
        if not peek:
            genes = pick_genes(X[train], y[train])   # chosen without the test patients
        model = fit(X[train][:, genes], y[train])
        right += (predict(model, X[test][:, genes]) == y[test]).sum()
    return right / len(y)


def one_study(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(PATIENTS, GENES))
    y = rng.permutation(np.arange(PATIENTS) % 2)
    wrong = cross_validate(X, y, rng, peek=True)
    right = cross_validate(X, y, rng, peek=False)
    genes = pick_genes(X, y)
    new_X, new_y = rng.normal(size=(5000, GENES)), rng.integers(0, 2, 5000)
    real = (predict(fit(X[:, genes], y), new_X[:, genes]) == new_y).mean()
    return wrong, right, real


if __name__ == "__main__":
    print("study   peeked first   honest   5,000 new patients")
    scores = np.array([one_study(s) for s in range(50)])
    for s in range(5):
        print(f"{s:5}   {scores[s, 0]:12.0%}   {scores[s, 1]:6.0%}   {scores[s, 2]:18.0%}")
    print("\nOver 50 made-up studies")
    for name, col in zip(("peeked first", "honest", "new patients"), scores.T):
        print(f"  {name:13} average {col.mean():.0%}, from {col.min():.0%} to {col.max():.0%}")
