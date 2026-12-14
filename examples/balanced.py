"""Paired checks of class weights after random resampling, with two controls."""

import argparse
import csv
import sys
from itertools import combinations

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from threadpoolctl import threadpool_limits

from imbharness.data import synthetic_credit, temporal_split
from imbharness.operators import apply_resample, fit_logit


def split(dataset, seed):
    if dataset == "synthetic":
        train, valid, _ = temporal_split(*synthetic_credit(seed=seed))
        return train[0], train[1], valid[0], valid[1]
    if dataset != "digits":
        raise ValueError(dataset)
    X, y = load_digits(return_X_y=True)
    y = (y == 9).astype(int)
    x, v, t, u = train_test_split(X / 16.0, y, test_size=0.3,
                                  stratify=y, random_state=seed)
    return x, t, v, u


def compare(dataset, seed):
    X, y, valid, target = split(dataset, seed)
    models = []
    rows = []
    for mode in ("none", "undersample", "oversample", "partial", "other_seed"):
        # Only the last control changes the training rows between the fits.
        method = "undersample" if mode == "other_seed" else mode
        rng = np.random.default_rng(seed)
        if mode == "partial":
            pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            idx = np.r_[pos, rng.choice(neg, 2 * len(pos), replace=False)]
            rng.shuffle(idx)
            x, t = X[idx], y[idx]
        else:
            x, t = apply_resample(X, y, method, rng)
        xb, tb = x, t
        if mode == "other_seed":
            xb, tb = apply_resample(X, y, method, np.random.default_rng(seed + 1))
        weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=tb)
        pair = []
        for features, labels, weight in [(x, t, None), (xb, tb, "balanced")]:
            model = fit_logit(features, labels, weight)
            params = np.r_[model.intercept_, model.coef_.ravel()]
            prob = model.predict_proba(valid)[:, 1]
            pair.append((params, prob))
            if mode not in ("partial", "other_seed"):
                models.append((params, prob))
        (a, pa), (b, pb) = pair
        n0, n1 = np.bincount(tb)
        row = dict(dataset=dataset, seed=seed, mode=mode, n0=n0, n1=n1,
                   w0=weights[0], w1=weights[1], n_valid=len(target),
                   max_param_diff=np.max(abs(a-b)), max_prob_diff=np.max(abs(pa-pb)),
                   flips=int(np.sum((pa >= 0.5) != (pb >= 0.5))))
        rows.append(row)

    def same(left, right):
        return all(np.allclose(a, b, rtol=0, atol=1e-12) for a, b in zip(left, right))

    matches = [(i, j) for i, j in combinations(range(len(models)), 2)
               if same(models[i], models[j])]
    if matches != [(2, 3), (4, 5)]:
        raise AssertionError((dataset, seed, matches))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=30, help="run seeds 0 to N-1")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    writer = None
    with threadpool_limits(limits=1):
        for dataset in ("synthetic", "digits"):
            for seed in range(args.seeds):
                rows = compare(dataset, seed)
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
                    writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
