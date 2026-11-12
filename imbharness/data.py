from __future__ import annotations

import numpy as np
from sklearn.datasets import make_classification


def synthetic_credit(n: int = 4000, ir: float = 20.0, seed: int = 0):
    """Imbalanced tabular toy set with a time index for temporal split."""
    n_pos = max(int(n / (ir + 1)), 30)
    n_neg = n - n_pos
    X, y = make_classification(
        n_samples=n,
        n_features=16,
        n_informative=8,
        n_redundant=2,
        weights=[n_neg / n, n_pos / n],
        flip_y=0.02,
        class_sep=0.8,
        random_state=seed,
    )
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 1, size=n))
    order = np.argsort(t)
    return X[order], y[order], t[order]


def temporal_split(X, y, t, train=0.6, val=0.2):
    n = len(y)
    i1 = int(n * train)
    i2 = int(n * (train + val))
    return (X[:i1], y[:i1], t[:i1]), (X[i1:i2], y[i1:i2], t[i1:i2]), (X[i2:], y[i2:], t[i2:])
