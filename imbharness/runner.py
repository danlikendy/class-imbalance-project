from __future__ import annotations

import json
from itertools import product

import numpy as np

from imbharness.diagnose import diagnose
from imbharness.metrics import threshold_report
from imbharness.operators import apply_resample, f1_threshold, fit_model, predict_scores, tune_threshold
from imbharness.spec import DEFAULT_SPEC, Spec


WEIGHTS = (None, "balanced")


def run_trial(
    X_tr,
    y_tr,
    X_va,
    y_va,
    spec: Spec,
    class_weight,
    resample,
    seed: int = 0,
    model_name: str = "logit",
    calibrate: bool = False,
):
    rng = np.random.default_rng(seed)
    Xr, yr = apply_resample(X_tr, y_tr, resample, rng)
    model = fit_model(Xr, yr, class_weight, model_name, seed, calibrate)
    scores = predict_scores(model, X_va)
    t_cost, rep_cost = tune_threshold(y_va, scores, spec)
    t_f1 = f1_threshold(y_va, scores)
    return {
        "class_weight": class_weight,
        "resample": resample,
        "model_name": model_name,
        "t_cost": t_cost,
        "t_f1": t_f1,
        "val_cost": rep_cost,
        "model": model,
        "J": rep_cost["J"],
    }


def _better(trial: dict, best: dict) -> bool:
    if trial["J"] < best["J"] - 1e-6:
        return True
    if trial["J"] > best["J"] + 1e-6:
        return False
    return _simplicity(trial) < _simplicity(best)


def _simplicity(trial: dict) -> tuple:
    resample_rank = {"none": 0, "undersample": 1, "oversample": 2, "smote": 3}[trial["resample"]]
    weight_rank = 0 if not trial["class_weight"] else 1
    model_rank = 0 if trial["model_name"] == "logit" else 1
    return resample_rank, weight_rank, model_rank


def evaluate_frozen(model, t, X, y, spec: Spec) -> dict:
    scores = predict_scores(model, X)
    return threshold_report(y, scores, t, spec)


def run_search(
    X_tr,
    y_tr,
    X_va,
    y_va,
    X_te,
    y_te,
    spec: Spec | None = None,
    seed: int = 0,
    models: tuple[str, ...] = ("logit",),
    resamples: tuple[str, ...] = ("none", "undersample", "oversample"),
    calibrate: bool = False,
) -> dict:
    spec = spec or DEFAULT_SPEC
    card = diagnose(X_tr, y_tr, X_va, y_va)
    trials = []
    best = None
    space = product(models, WEIGHTS, resamples)
    for model_name, cw, rs in space:
        trial = run_trial(
            X_tr,
            y_tr,
            X_va,
            y_va,
            spec,
            cw,
            rs,
            seed=seed,
            model_name=model_name,
            calibrate=calibrate,
        )
        rec = {
            "model": model_name,
            "class_weight": trial["class_weight"],
            "resample": trial["resample"],
            "t_cost": trial["t_cost"],
            "t_f1": trial["t_f1"],
            "J": trial["J"],
            "val_cost_per_row": trial["val_cost"]["cost_per_row"],
            "val_expected_cost": trial["val_cost"]["expected_cost"],
            "val_recall": trial["val_cost"]["recall"],
            "val_precision": trial["val_cost"]["precision"],
        }
        trials.append(rec)
        if best is None or _better(trial, best):
            best = trial
    test_cost = evaluate_frozen(best["model"], best["t_cost"], X_te, y_te, spec)
    test_f1_rule = evaluate_frozen(best["model"], best["t_f1"], X_te, y_te, spec)
    test_half = evaluate_frozen(best["model"], 0.5, X_te, y_te, spec)
    report = {
        "diagnose": card,
        "spec": {"c_fn": spec.c_fn, "c_fp": spec.c_fp},
        "best_config": {
            "model": best["model_name"],
            "class_weight": best["class_weight"],
            "resample": best["resample"],
            "threshold": best["t_cost"],
            "calibrate": calibrate,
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
