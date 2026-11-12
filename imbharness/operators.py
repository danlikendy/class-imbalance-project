from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight

from imbharness.metrics import objective, threshold_report
from imbharness.spec import Spec


def apply_resample(X, y, mode: str, rng: np.random.Generator):
    X = np.asarray(X)
    y = np.asarray(y)
    if mode in (None, "none"):
        return X, y
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if mode == "undersample":
        take = rng.choice(neg, size=min(len(neg), max(len(pos), 1)), replace=False)
        idx = np.concatenate([pos, take])
        rng.shuffle(idx)
        return X[idx], y[idx]
    if mode == "oversample":
        extra = rng.choice(pos, size=max(len(neg) - len(pos), 0), replace=True)
        idx = np.concatenate([np.arange(len(y)), extra])
        rng.shuffle(idx)
        return X[idx], y[idx]
    raise ValueError(f"unknown resample mode: {mode}")


def fit_logit(X, y, class_weight):
    clf = LogisticRegression(max_iter=200, class_weight=class_weight)
    clf.fit(X, y)
    return clf


def predict_scores(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def tune_threshold(y_val, scores, spec: Spec) -> tuple[float, dict]:
    grid = np.linspace(0.01, 0.99, spec.n_thresholds)
    best_t, best_j, best_rep = 0.5, float("inf"), {}
    for t in grid:
        pred = (scores >= t).astype(int)
        j = objective(y_val, pred, spec)
        if j < best_j:
            best_j = j
            best_t = float(t)
            best_rep = threshold_report(y_val, scores, t, spec)
    return best_t, best_rep


def f1_threshold(y_val, scores) -> float:
    from sklearn.metrics import f1_score

    grid = np.linspace(0.01, 0.99, 99)
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        f1 = f1_score(y_val, (scores >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def sample_weight_balanced(y):
    return compute_sample_weight("balanced", y)
