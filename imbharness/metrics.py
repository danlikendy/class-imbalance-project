from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from imbharness.spec import Spec


def expected_cost(y_true, y_pred, spec: Spec) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(spec.c_fn * fn + spec.c_fp * fp)


def rates(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    n_pos = max(tp + fn, 1)
    n_neg = max(tn + fp, 1)
    return {
        "fpr": float(fp / n_neg),
        "recall": float(tp / n_pos),
        "precision": float(tp / max(tp + fp, 1)),
    }


def constraint_penalty(y_true, y_pred, spec: Spec) -> float:
    r = rates(y_true, y_pred)
    pen = 0.0
    if spec.max_fpr is not None and r["fpr"] > spec.max_fpr:
        pen += spec.penalty * (r["fpr"] - spec.max_fpr)
    if spec.min_recall is not None and r["recall"] < spec.min_recall:
        pen += spec.penalty * (spec.min_recall - r["recall"])
    return pen


def objective(y_true, y_pred, spec: Spec) -> float:
    return expected_cost(y_true, y_pred, spec) + constraint_penalty(y_true, y_pred, spec)


def ranking_metrics(y_true, scores) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
    }


def threshold_report(y_true, scores, t: float, spec: Spec) -> dict:
    pred = (np.asarray(scores) >= t).astype(int)
    out = ranking_metrics(y_true, scores)
    out.update(rates(y_true, pred))
    out["f1"] = float(f1_score(y_true, pred, zero_division=0))
    cost = expected_cost(y_true, pred, spec)
    out["expected_cost"] = cost
    out["cost_per_row"] = float(cost / max(len(y_true), 1))
    out["J"] = objective(y_true, pred, spec)
    out["threshold"] = float(t)
    return out
