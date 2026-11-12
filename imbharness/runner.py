from __future__ import annotations

import json
from itertools import product

import numpy as np

from imbharness.diagnose import diagnose
from imbharness.metrics import threshold_report
from imbharness.operators import apply_resample, fit_logit, f1_threshold, predict_scores, tune_threshold
from imbharness.spec import DEFAULT_SPEC, Spec


SEARCH_SPACE = {
    "class_weight": [None, "balanced"],
    "resample": ["none", "undersample", "oversample"],
}


def run_trial(X_tr, y_tr, X_va, y_va, spec: Spec, class_weight, resample, seed: int = 0):
    rng = np.random.default_rng(seed)
    Xr, yr = apply_resample(X_tr, y_tr, resample, rng)
    model = fit_logit(Xr, yr, class_weight)
    scores = predict_scores(model, X_va)
    t_cost, rep_cost = tune_threshold(y_va, scores, spec)
    t_f1 = f1_threshold(y_va, scores)
    return {
        "class_weight": class_weight,
        "resample": resample,
        "t_cost": t_cost,
        "t_f1": t_f1,
        "val_cost": rep_cost,
        "model": model,
        "J": rep_cost["J"],
    }


def evaluate_frozen(model, t, X, y, spec: Spec) -> dict:
    scores = predict_scores(model, X)
    return threshold_report(y, scores, t, spec)


def run_search(X_tr, y_tr, X_va, y_va, X_te, y_te, spec: Spec | None = None, seed: int = 0) -> dict:
    spec = spec or DEFAULT_SPEC
    card = diagnose(X_tr, y_tr, X_va, y_va)
    trials = []
    best = None
    for cw, rs in product(SEARCH_SPACE["class_weight"], SEARCH_SPACE["resample"]):
        trial = run_trial(X_tr, y_tr, X_va, y_va, spec, cw, rs, seed=seed)
        rec = {k: trial[k] for k in ("class_weight", "resample", "t_cost", "t_f1", "J")}
        rec["val_expected_cost"] = trial["val_cost"]["expected_cost"]
        trials.append(rec)
        if best is None or trial["J"] < best["J"]:
            best = trial
    test_cost = evaluate_frozen(best["model"], best["t_cost"], X_te, y_te, spec)
    test_f1_rule = evaluate_frozen(best["model"], best["t_f1"], X_te, y_te, spec)
    test_half = evaluate_frozen(best["model"], 0.5, X_te, y_te, spec)
    report = {
        "diagnose": card,
        "spec": {"c_fn": spec.c_fn, "c_fp": spec.c_fp},
        "best_config": {
            "class_weight": best["class_weight"],
            "resample": best["resample"],
            "threshold": best["t_cost"],
        },
        "trials": trials,
        "test": {
            "cost_threshold": test_cost,
            "f1_threshold": test_f1_rule,
            "threshold_0_5": test_half,
        },
    }
    return report


def dumps(report: dict) -> str:
    def _default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return str(o)

    return json.dumps(report, indent=2, default=_default)
