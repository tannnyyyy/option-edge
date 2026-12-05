"""Controlled Data Leakage Audit: Literature Random-Shuffle vs OptionEdge Purged Walk-Forward.

Runs the EXACT same 25-feature Multi-Modal pipeline (10 PCA components of frozen
w30_plain ViT embeddings + 15 top domain options/technical features) under two
explicitly labeled validation protocols on both 1d and 5d horizons:

    1. Leaky Protocol (Literature Baseline Reproduction):
       `train_test_split(test_size=0.2, shuffle=True, random_state=42)` with global
       scaling/PCA and overlapping 30-bar candlestick charts + overlapping 5d forward
       return windows shared across train and test (reproducing Sherasiya 2025 /
       Kpereobong et al. 2025 methodology).
    2. Strict Production Protocol (OptionEdge):
       5-Fold Expanding-Window Purged Walk-Forward (`purge_gap=1` for 1d, `purge_gap=5`
       for 5d), fold-only StandardScaler + PCA fit strictly on `fit_idx`.

Saves results to `results/leakage_audit.csv`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ensemble.fusion_v2 import (  # noqa: E402
    EMBED_CACHE_PATH,
    PCA_COMPONENTS,
    PLAIN_CHART_DIR,
    TOP15_FEATURES,
    build_fold_multimodal_25_features,
    extract_frozen_vit_embeddings,
)
from models.walk_forward import (  # noqa: E402
    compute_classification_metrics,
    generate_purged_walk_forward_splits,
)

DATASET_PATH = PROJECT_ROOT / "features" / "dataset.parquet"
RESULTS_DIR = PROJECT_ROOT / "results"
SEED = 42


def _make_models() -> dict[str, Any]:
    return {
        "multimodal_xgb": XGBClassifier(
            max_depth=4,
            n_estimators=250,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=-1,
            tree_method="hist",
        ),
        "multimodal_rf": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=5,
            random_state=SEED,
            n_jobs=-1,
        ),
    }


def run_leakage_audit() -> pd.DataFrame:
    """Execute controlled leakage audit and save results/leakage_audit.csv."""
    print("=== OptionEdge Controlled Data Leakage Audit ===")
    df = pd.read_parquet(DATASET_PATH).sort_values("date", ascending=True).reset_index(drop=True)
    X_top15 = df[TOP15_FEATURES].to_numpy(dtype=np.float64)
    vit_embs = extract_frozen_vit_embeddings(df["date"], PLAIN_CHART_DIR, EMBED_CACHE_PATH)

    # Global leaky feature matrix (fit scaler & PCA across full timeline as in naive pipelines)
    emb_scaled_all = StandardScaler().fit_transform(vit_embs)
    emb_pca_all = PCA(n_components=PCA_COMPONENTS, random_state=SEED).fit_transform(emb_scaled_all)
    tab_scaled_all = StandardScaler().fit_transform(X_top15)
    X_mm25_global = np.hstack([tab_scaled_all, emb_pca_all]).astype(np.float64)

    horizons = [
        ("target_1d", 1),
        ("target_5d", 5),
    ]

    audit_rows: list[dict[str, Any]] = []

    for target_col, purge_gap in horizons:
        y = df[target_col].to_numpy(dtype=np.int64)

        # --- 1. LEAKY PROTOCOL: Random 80/20 shuffle split ---
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_mm25_global,
            y,
            test_size=0.20,
            shuffle=True,
            random_state=SEED,
        )
        for m_name, clf in _make_models().items():
            clf.fit(X_tr, y_tr)
            probs = clf.predict_proba(X_te)[:, 1]
            m = compute_classification_metrics(y_te, probs)
            audit_rows.append(
                {
                    "protocol": f"Leaky Random Split (80/20 shuffle) [{m_name}]",
                    "horizon": target_col,
                    "accuracy": round(m["accuracy"], 4),
                    "f1": round(m["f1"], 4),
                    "roc_auc": round(m["roc_auc"], 4),
                    "leakage_status": "LEAKY (Literature Reproduction)",
                    "explanation": (
                        "Adjacent trading days share 29/30 identical chart candles, rolling "
                        "options/indicator state, and overlapping forward return windows across "
                        "train/test (reproducing Sherasiya 2025 / Kpereobong 2025 flaw)."
                    ),
                }
            )

        # --- 2. STRICT PRODUCTION PROTOCOL: 5-Fold Purged Walk-Forward ---
        folds = generate_purged_walk_forward_splits(
            df["date"],
            n_splits=5,
            min_train_size=480,
            test_size=140,
            purge_gap=purge_gap,
            val_frac=0.15,
        )

        oof_y: list[np.ndarray] = []
        oof_probs: dict[str, list[np.ndarray]] = {"multimodal_xgb": [], "multimodal_rf": []}
        for fold in folds:
            X_mm25_fold = build_fold_multimodal_25_features(vit_embs, X_top15, fold.fit_idx)
            for m_name, clf in _make_models().items():
                clf.fit(X_mm25_fold[fold.train_idx], y[fold.train_idx])
                oof_probs[m_name].append(clf.predict_proba(X_mm25_fold[fold.test_idx])[:, 1])
            oof_y.append(y[fold.test_idx])

        y_all = np.concatenate(oof_y)
        for m_name, plist in oof_probs.items():
            p_all = np.concatenate(plist)
            m = compute_classification_metrics(y_all, p_all)
            audit_rows.append(
                {
                    "protocol": f"Strict Purged Walk-Forward (purge={purge_gap}) [{m_name}]",
                    "horizon": target_col,
                    "accuracy": round(m["accuracy"], 4),
                    "f1": round(m["f1"], 4),
                    "roc_auc": round(m["roc_auc"], 4),
                    "leakage_status": "ZERO LEAKAGE (OptionEdge Production)",
                    "explanation": (
                        f"Strictly chronological expanding folds with {purge_gap}-day purge gap "
                        "and fold-isolated scaler/PCA; zero overlapping windows or look-ahead."
                    ),
                }
            )

    audit_df = pd.DataFrame(audit_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "leakage_audit.csv"
    audit_df.to_csv(out_path, index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    print(f"\nSaved controlled leakage audit: {out_path}")
    print(
        audit_df[
            ["protocol", "horizon", "accuracy", "f1", "roc_auc", "leakage_status"]
        ].to_string(index=False)
    )
    return audit_df


if __name__ == "__main__":
    run_leakage_audit()
