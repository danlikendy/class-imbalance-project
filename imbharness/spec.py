from dataclasses import dataclass


@dataclass
class Spec:
    c_fn: float = 5.0
    c_fp: float = 1.0
    max_fpr: float | None = None
    min_recall: float | None = None
    penalty: float = 1000.0
    n_thresholds: int = 99


DEFAULT_SPEC = Spec()
