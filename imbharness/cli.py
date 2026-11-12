from imbharness.data import synthetic_credit, temporal_split
from imbharness.runner import dumps, run_search
from imbharness.spec import Spec


def main():
    X, y, t = synthetic_credit()
    (Xtr, ytr, _), (Xva, yva, _), (Xte, yte, _) = temporal_split(X, y, t)
    spec = Spec(c_fn=5.0, c_fp=1.0)
    report = run_search(Xtr, ytr, Xva, yva, Xte, yte, spec=spec)
    print(dumps(report))


if __name__ == "__main__":
    main()
