"""Purged Expanding-Window Walk-Forward Splitter & Classification Metrics for OptionEdge.

Enforces strict chronological ordering and purge gaps between train/val/test
so no training label overlaps with any validation or test window.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class WalkForwardFold:
    fold: int
    train_start_idx: int
    train_end_idx: int  # inclusive
    fit_start_idx: int
    fit_end_idx: int  # inclusive
    val_start_idx: int
    val_end_idx: int  # inclusive
    test_start_idx: int
    test_end_idx: int  # inclusive
    purge_gap: int
    train_start_date: str
    train_end_date: str
    val_start_date: str
    val_end_date: str
    test_start_date: str
    test_end_date: str
    n_train: int
    n_fit: int
    n_val: int
    n_test: int

    @property
    def train_idx(self) -> np.ndarray:
        return np.arange(self.train_start_idx, self.train_end_idx + 1, dtype=np.int64)

    @property
    def fit_idx(self) -> np.ndarray:
        return np.arange(self.fit_start_idx, self.fit_end_idx + 1, dtype=np.int64)

    @property
    def val_idx(self) -> np.ndarray:
        return np.arange(self.val_start_idx, self.val_end_idx + 1, dtype=np.int64)

    @property
    def test_idx(self) -> np.ndarray:
        return np.arange(self.test_start_idx, self.test_end_idx + 1, dtype=np.int64)


def generate_purged_walk_forward_splits(
    dates: pd.Series | pd.DatetimeIndex,
    *,
    n_splits: int = 5,
    min_train_size: int = 480,
    test_size: int = 140,
    purge_gap: int = 1,
    val_frac: float = 0.15,
) -> list[WalkForwardFold]:
    """Create expanding-window purged walk-forward splits with strict anti-leakage assertions.

    The 5 test folds are placed consecutively at the end of the dataset:
        fold k test range = [first_test_start + (k-1)*test_size, first_test_start + k*test_size - 1]
    leaving an expanding training window ending strictly at `test_start - purge_gap - 1`.
    Inside each training fold, the final `val_frac` (~15%) is carved out chronologically
    as an internal validation split with a `purge_gap` separating `fit_idx` and `val_idx`.
    """
    dt = pd.to_datetime(dates).reset_index(drop=True)
    n_total = len(dt)
    assert dt.is_monotonic_increasing, "Dates must be strictly ascending"
    assert dt.is_unique, "Dates must be unique"

    total_test = n_splits * test_size
    first_test_start = n_total - total_test
    min_required_start = min_train_size + purge_gap
    if first_test_start < min_required_start:
        raise ValueError(
            f"Not enough rows ({n_total}) for n_splits={n_splits}, test_size={test_size}, "
            f"min_train_size={min_train_size}, purge_gap={purge_gap}."
        )

    folds: list[WalkForwardFold] = []
    for k in range(n_splits):
        test_start = first_test_start + k * test_size
        test_end = test_start + test_size - 1
        train_start = 0
        train_end = test_start - purge_gap - 1  # guarantees max(train_idx) + purge_gap < min(test_idx)

        n_train = train_end - train_start + 1
        assert n_train >= min_train_size, f"Fold {k+1} n_train={n_train} < {min_train_size}"

        # Chronological internal validation tail of training fold with purge gap
        n_val = max(30, int(round(n_train * val_frac)))
        val_end = train_end
        val_start = val_end - n_val + 1
        fit_start = train_start
        fit_end = val_start - purge_gap - 1
        n_fit = fit_end - fit_start + 1
        assert n_fit >= 100, f"Fold {k+1} n_fit={n_fit} too small"

        # Mandatory anti-leakage assertions
        assert train_end + purge_gap < test_start, (
            f"Fold {k+1} purge gap violated: {train_end} + {purge_gap} >= {test_start}"
        )
        assert dt.iloc[train_end] < dt.iloc[test_start], (
            f"Fold {k+1} date ordering violated: {dt.iloc[train_end]} >= {dt.iloc[test_start]}"
        )
        assert fit_end + purge_gap < val_start, (
            f"Fold {k+1} internal val purge gap violated: {fit_end} + {purge_gap} >= {val_start}"
        )
        assert dt.iloc[fit_end] < dt.iloc[val_start], (
            f"Fold {k+1} internal val date ordering violated"
        )

        folds.append(
            WalkForwardFold(
                fold=k + 1,
                train_start_idx=int(train_start),
                train_end_idx=int(train_end),
                fit_start_idx=int(fit_start),
                fit_end_idx=int(fit_end),
                val_start_idx=int(val_start),
                val_end_idx=int(val_end),
                test_start_idx=int(test_start),
                test_end_idx=int(test_end),
                purge_gap=int(purge_gap),
                train_start_date=dt.iloc[train_start].strftime("%Y-%m-%d"),
                train_end_date=dt.iloc[train_end].strftime("%Y-%m-%d"),
                val_start_date=dt.iloc[val_start].strftime("%Y-%m-%d"),
                val_end_date=dt.iloc[val_end].strftime("%Y-%m-%d"),
                test_start_date=dt.iloc[test_start].strftime("%Y-%m-%d"),
                test_end_date=dt.iloc[test_end].strftime("%Y-%m-%d"),
                n_train=int(n_train),
                n_fit=int(n_fit),
                n_val=int(n_val),
                n_test=int(test_size),
            )
        )

    return folds


def save_walk_forward_splits(
    folds: list[WalkForwardFold],
    output_path: str | Path,
    *,
    target_col: str = "target_1d",
    dataset_rows: int | None = None,
) -> Path:
    """Persist exact walk-forward fold indices and date boundaries to JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "target_col": target_col,
        "n_splits": len(folds),
        "purge_gap": folds[0].purge_gap if folds else 0,
        "dataset_rows": dataset_rows,
        "folds": [asdict(f) for f in folds],
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def load_walk_forward_splits(input_path: str | Path) -> list[WalkForwardFold]:
    """Load saved walk-forward fold definitions from JSON."""
    payload = json.loads(Path(input_path).read_text(encoding="utf-8"))
    return [WalkForwardFold(**f) for f in payload["folds"]]


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error (ECE) over [0, 1]."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y_true)
    if n == 0:
        return float("nan")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        if count > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (count / n) * abs(acc - conf)
    return float(ece)


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute standard probabilistic & thresholded classification metrics."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y_pred = (yp >= threshold).astype(np.int64)

    has_both_classes = len(np.unique(yt)) == 2
    roc_auc = float(roc_auc_score(yt, yp)) if has_both_classes else float("nan")

    return {
        "n_samples": int(len(yt)),
        "accuracy": float(accuracy_score(yt, y_pred)),
        "precision": float(precision_score(yt, y_pred, zero_division=0)),
        "recall": float(recall_score(yt, y_pred, zero_division=0)),
        "f1": float(f1_score(yt, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(yt, y_pred)) if len(np.unique(y_pred)) > 1 else 0.0,
        "roc_auc": roc_auc,
        "brier_score": float(brier_score_loss(yt, yp)),
        "ece": compute_ece(yt, yp, n_bins=10),
    }
