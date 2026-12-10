from __future__ import annotations

import argparse
from pathlib import Path

from imbharness.data import synthetic_credit, temporal_split
from imbharness.runner import dumps, run_search
from imbharness.spec import Spec


def main():
    args = _args()
    spec = Spec(c_fn=args.c_fn, c_fp=args.c_fp)
    models = tuple(args.models.split(","))
    resamples = tuple(args.resamples.split(","))
    if args.dataset == "synthetic":
        X, y, t = synthetic_credit(seed=args.seed)
        (Xtr, ytr, _), (Xva, yva, _), (Xte, yte, _) = temporal_split(X, y, t)
        meta = {
            "dataset": "synthetic",
            "split": "temporal_60_20_20",
            "time_column": "uniform_order",
            "n": int(len(y)),
            "n_train": int(len(ytr)),
            "n_val": int(len(yva)),
            "n_test": int(len(yte)),
            "n_features": int(Xtr.shape[1]),
            "seed": args.seed,
        }
    else:
        from imbharness.datasets import load_splits

        Xtr, ytr, Xva, yva, Xte, yte, meta = load_splits(args.dataset, args.seed)
    report = run_search(
        Xtr,
        ytr,
        Xva,
        yva,
        Xte,
        yte,
        spec=spec,
        seed=args.seed,
        models=models,
        resamples=resamples,
        calibrate=args.calibrate,
    )
    report["data"] = meta
    text = render(report)
    print(text)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dumps(report) + "\n")
        print(f"\nwritten {path}")


def render(report: dict) -> str:
    data = report["data"]
    card = report["diagnose"]
    lines = [
        f"{data['dataset']}  n={data['n']}  train={data['n_train']}  features={data['n_features']}",
        f"split={data['split']}  time={data['time_column']}  seed={data['seed']}",
        f"ir_train={card['ir']:.3f}  pos={card['n_pos']}  mean_psi={card.get('mean_psi', float('nan')):.4f}",
        f"c_fn={report['spec']['c_fn']}  c_fp={report['spec']['c_fp']}  calibrate={report['best_config']['calibrate']}",
        "",
        f"{'model':<10} {'weight':<10} {'resample':<12} {'t':>6} {'cost/row':>10} {'recall':>8} {'precision':>10}",
    ]
    for trial in report["trials"]:
        weight = trial["class_weight"] or "none"
        lines.append(
            f"{trial['model']:<10} {weight:<10} {trial['resample']:<12} "
            f"{trial['t_cost']:6.2f} {trial['val_cost_per_row']:10.4f} "
            f"{trial['val_recall']:8.3f} {trial['val_precision']:10.3f}"
        )
    best = report["best_config"]
    lines.append("")
    lines.append(
        f"best  {best['model']}  weight={best['class_weight'] or 'none'}  "
        f"resample={best['resample']}  t={best['threshold']:.2f}"
    )
    for name, block in report["test"].items():
        lines.append(
            f"test {name:<16} t={block['threshold']:.2f}  "
            f"cost/row={block['cost_per_row']:.4f}  recall={block['recall']:.3f}  "
            f"precision={block['precision']:.3f}  f1={block['f1']:.3f}  "
            f"pr_auc={block['pr_auc']:.3f}  roc_auc={block['roc_auc']:.3f}"
        )
    return "\n".join(lines)


def _args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("synthetic", "credit-g", "giveme"), default="synthetic")
    parser.add_argument("--models", default="logit")
    parser.add_argument("--resamples", default="none,undersample,oversample")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--c-fn", type=float, default=5.0)
    parser.add_argument("--c-fp", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="")
    return parser.parse_args()


if __name__ == "__main__":
    main()
