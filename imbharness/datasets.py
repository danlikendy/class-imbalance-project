from __future__ import annotations

from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# OpenML ids. Give Me Some Credit is the Kaggle training table, without a date column.
# Its ARFF breaks the current scikit-learn parser, so that table is read as parquet.
OPENML = {
    "credit-g": {"data_id": 31, "target": "class", "positive": "bad"},
    "giveme": {"data_id": 45577, "target": "SeriousDlqin2yrs", "positive": "1"},
}
PARQUET = {
    45577: "https://openml.org/datasets/0004/45577/dataset_45577.pq",
}


def load_splits(name: str, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    spec = OPENML[name]
    frame, target = _fetch(spec["data_id"], spec["target"])
    y = _as_positive(target, spec["positive"])
    X_tr, X_va, X_te, y_tr, y_va, y_te = _stratified(frame, y, seed)
    X_tr, X_va, X_te = _design(X_tr, X_va, X_te)
    meta = {
        "dataset": name,
        "openml_id": spec["data_id"],
        "positive": spec["positive"],
        "split": "stratified_random_60_20_20",
        "time_column": None,
        "n": int(len(y)),
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_va)),
        "n_test": int(len(y_te)),
        "n_features": int(X_tr.shape[1]),
        "seed": seed,
    }
    return X_tr, y_tr, X_va, y_va, X_te, y_te, meta


def _fetch(data_id: int, target: str) -> tuple[pd.DataFrame, pd.Series]:
    if data_id in PARQUET:
        return _fetch_parquet(data_id, target)
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
    frame = bunch.frame
    if target in frame.columns:
        y = frame[target]
        X = frame.drop(columns=[target])
    else:
        X = bunch.data
        y = bunch.target
        y.name = target
    return X, y


def _fetch_parquet(data_id: int, target: str) -> tuple[pd.DataFrame, pd.Series]:
    cache = Path.home() / ".cache" / "imbharness" / f"{data_id}.pq"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists() or cache.stat().st_size == 0:
        cache.write_bytes(urlopen(PARQUET[data_id], timeout=120).read())
    frame = pd.read_parquet(cache)
    y = frame[target]
    X = frame.drop(columns=[target])
    return X, y


def _as_positive(y: pd.Series, positive: str) -> np.ndarray:
    labels = y.astype(str).str.replace(r"\.0$", "", regex=True)
    found = set(labels.unique())
    if positive not in found:
        raise ValueError(f"метка {positive!r} не найдена, в столбце есть {sorted(found)}")
    return (labels == positive).to_numpy(dtype=np.int8)


def _stratified(X: pd.DataFrame, y: np.ndarray, seed: int):
    X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=seed)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def _design(X_tr: pd.DataFrame, X_va: pd.DataFrame, X_te: pd.DataFrame):
    numeric = [c for c in X_tr.columns if pd.api.types.is_numeric_dtype(X_tr[c])]
    categorical = [c for c in X_tr.columns if c not in numeric]
    parts = []
    if numeric:
        parts.append(
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                numeric,
            )
        )
    if categorical:
        parts.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            )
        )
    pre = ColumnTransformer(parts)
    return (
        np.asarray(pre.fit_transform(X_tr), dtype=np.float32),
        np.asarray(pre.transform(X_va), dtype=np.float32),
        np.asarray(pre.transform(X_te), dtype=np.float32),
    )
