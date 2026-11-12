from __future__ import annotations

import numpy as np
from sklearn.metrics import pairwise_distances


def imbalance_ratio(y) -> float:
    y = np.asarray(y)
    n_pos = max((y == 1).sum(), 1)
    n_neg = max((y == 0).sum(), 1)
    return float(n_neg / n_pos)


def psi(expected, actual, bins: int = 10) -> float:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    qs = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(expected, qs))
    if len(edges) < 3:
        return 0.0
    e_hist, _ = np.histogram(expected, bins=edges)
    a_hist, _ = np.histogram(actual, bins=edges)
    e = np.clip(e_hist / max(e_hist.sum(), 1), 1e-6, 1)
    a = np.clip(a_hist / max(a_hist.sum(), 1), 1e-6, 1)
    return float(np.sum((a - e) * np.log(a / e)))


def overlap_proxy(X, y, sample: int = 200) -> float:
    """Mean nearest opposite-class distance (lower = more overlap)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    rng = np.random.default_rng(0)
    pos = X[y == 1]
    neg = X[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    if len(pos) > sample:
        pos = pos[rng.choice(len(pos), sample, replace=False)]
    if len(neg) > sample:
        neg = neg[rng.choice(len(neg), sample, replace=False)]
    d = pairwise_distances(pos, neg).min(axis=1)
    return float(np.mean(d))


def diagnose(X_train, y_train, X_val=None, y_val=None) -> dict:
    card = {
        "n_train": int(len(y_train)),
        "n_pos": int((np.asarray(y_train) == 1).sum()),
        "ir": imbalance_ratio(y_train),
        "n_features": int(np.asarray(X_train).shape[1]),
        "overlap_proxy": overlap_proxy(X_train, y_train),
    }
    if X_val is not None:
        xtr = np.asarray(X_train, dtype=float)
        xva = np.asarray(X_val, dtype=float)
        card["mean_psi"] = float(np.mean([psi(xtr[:, j], xva[:, j]) for j in range(xtr.shape[1])]))
        card["ir_val"] = imbalance_ratio(y_val)
    return card
