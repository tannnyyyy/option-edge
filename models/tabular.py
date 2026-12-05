"""Phase 3 Purged Walk-Forward Tabular Benchmark & Horizon Ablation for OptionEdge.

Trains and evaluates 8 tabular models strictly out-of-sample across 5 expanding-window
purged walk-forward folds on primary target `target_1d`:
    1. majority_baseline
    2. prev_direction_baseline
    3. logistic_regression
    4. random_forest
    5. xgboost
    6. lstm (PyTorch CUDA)
    7. tabular_transformer (PyTorch CUDA)
    8. tabular_ensemble (RF + XGB + LSTM + TabularTransformer)

Also runs a purged walk-forward horizon ablation (target_1d / target_3d / target_5d),
saves final-fold checkpoints to models/checkpoints/, saves all OOF predictions and
metrics to results/, and logs the Phase 3 summary to option_edge.db.
"""

from __future__ import annotations

import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.db import DEFAULT_DB_PATH, log_phase3_benchmark  # noqa: E402
from models.tabular_architectures import TabularLSTM, TabularTransformer  # noqa: E402
from models.walk_forward import (  # noqa: E402
    WalkForwardFold,
    compute_classification_metrics,
    generate_purged_walk_forward_splits,
    save_walk_forward_splits,
)

DATASET_PATH = PROJECT_ROOT / "features" / "dataset.parquet"
CONFIG_PATH = PROJECT_ROOT / "features" / "feature_config.json"
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

SEED = 42
SEQ_LEN = 20


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_sequences(
    X_scaled: np.ndarray,
    y: np.ndarray,
    indices: np.ndarray,
    seq_len: int = SEQ_LEN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice strictly backward-looking sequences [i - seq_len + 1, ..., i] for each index i."""
    valid_idx = indices[indices >= (seq_len - 1)]
    seqs = np.stack([X_scaled[i - seq_len + 1 : i + 1] for i in valid_idx], axis=0).astype(
        np.float32
    )
    targets = y[valid_idx].astype(np.float32)
    return seqs, targets, valid_idx


def train_sequence_model(
    model_cls: type[nn.Module],
    model_kwargs: dict[str, Any],
    X_fit_seq: np.ndarray,
    y_fit_seq: np.ndarray,
    X_val_seq: np.ndarray,
    y_val_seq: np.ndarray,
    X_test_seq: np.ndarray,
    device: torch.device,
    *,
    max_epochs: int = 60,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    patience: int = 12,
    seed: int = SEED,
) -> tuple[nn.Module, np.ndarray, np.ndarray]:
    """Train a PyTorch sequence model with AdamW, cosine LR, and early stopping on val_idx."""
    set_seed(seed)
    model = model_cls(**model_kwargs).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    fit_ds = TensorDataset(torch.from_numpy(X_fit_seq), torch.from_numpy(y_fit_seq))
    g = torch.Generator()
    g.manual_seed(seed)
    fit_loader = DataLoader(fit_ds, batch_size=batch_size, shuffle=True, generator=g)

    X_val_t = torch.from_numpy(X_val_seq).to(device)
    y_val_t = torch.from_numpy(y_val_seq).to(device)
    X_test_t = torch.from_numpy(X_test_seq).to(device)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for _epoch in range(max_epochs):
        model.train()
        for xb, yb in fit_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(X_val_t)).cpu().numpy().astype(np.float64)
        test_probs = torch.sigmoid(model(X_test_t)).cpu().numpy().astype(np.float64)

    return model, val_probs, test_probs


def run_horizon_ablation(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Run purged walk-forward ablation for LogReg, RF, and XGBoost across 1d, 3d, 5d."""
    X = df[feature_cols].to_numpy(dtype=np.float64)
    horizons = [
        ("target_1d", 1),
        ("target_3d", 3),
        ("target_5d", 5),
    ]

    rows: list[dict[str, Any]] = []
    for target_col, purge_gap in horizons:
        y = df[target_col].to_numpy(dtype=np.int64)
        folds = generate_purged_walk_forward_splits(
            df["date"],
            n_splits=5,
            min_train_size=480,
            test_size=140,
            purge_gap=purge_gap,
            val_frac=0.15,
        )

        oof_y: list[np.ndarray] = []
        oof_probs: dict[str, list[np.ndarray]] = {
            "logistic_regression": [],
            "random_forest": [],
            "xgboost": [],
        }

        for fold in folds:
            # Fit scaler strictly on train_idx for LogReg / RF
            scaler_tr = StandardScaler()
            X_tr = scaler_tr.fit_transform(X[fold.train_idx])
            X_te = scaler_tr.transform(X[fold.test_idx])
            y_tr = y[fold.train_idx]

            lr = LogisticRegression(C=0.1, max_iter=1000, random_state=SEED)
            lr.fit(X_tr, y_tr)
            oof_probs["logistic_regression"].append(lr.predict_proba(X_te)[:, 1])

            rf = RandomForestClassifier(
                n_estimators=300,
                max_depth=5,
                min_samples_leaf=15,
                random_state=SEED,
                n_jobs=-1,
            )
            rf.fit(X_tr, y_tr)
            oof_probs["random_forest"].append(rf.predict_proba(X_te)[:, 1])

            # Fit scaler strictly on fit_idx for early-stopped XGBoost
            scaler_fit = StandardScaler()
            X_fit = scaler_fit.fit_transform(X[fold.fit_idx])
            X_val = scaler_fit.transform(X[fold.val_idx])
            X_te_fit = scaler_fit.transform(X[fold.test_idx])

            xgb = XGBClassifier(
                n_estimators=400,
                max_depth=3,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                eval_metric="logloss",
                early_stopping_rounds=30,
                random_state=SEED,
                n_jobs=-1,
                tree_method="hist",
            )
            xgb.fit(
                X_fit,
                y[fold.fit_idx],
                eval_set=[(X_val, y[fold.val_idx])],
                verbose=False,
            )
            oof_probs["xgboost"].append(xgb.predict_proba(X_te_fit)[:, 1])
            oof_y.append(y[fold.test_idx])

        y_all = np.concatenate(oof_y)
        for model_name, probs_list in oof_probs.items():
            p_all = np.concatenate(probs_list)
            m = compute_classification_metrics(y_all, p_all)
            rows.append(
                {
                    "horizon": target_col,
                    "purge_gap": purge_gap,
                    "model": model_name,
                    **m,
                }
            )

    return pd.DataFrame(rows)


def run_phase3(
    dataset_path: Path = DATASET_PATH,
    config_path: Path = CONFIG_PATH,
    checkpoint_dir: Path = CHECKPOINT_DIR,
    results_dir: Path = RESULTS_DIR,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Execute complete Phase 3 walk-forward tabular training, evaluation, and ablation."""
    t0 = time.perf_counter()
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== OptionEdge Phase 3 Tabular Benchmark (device={device} | {device_name}) ===")

    df = pd.read_parquet(dataset_path).sort_values("date", ascending=True).reset_index(drop=True)
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    feature_cols: list[str] = cfg["feature_cols"]
    target_col = "target_1d"

    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df[target_col].to_numpy(dtype=np.int64)
    ret_1d = df["ret_1d"].to_numpy(dtype=np.float64)

    # 1. Generate & persist purged walk-forward splits (reused identically by Phase 4)
    folds: list[WalkForwardFold] = generate_purged_walk_forward_splits(
        df["date"],
        n_splits=5,
        min_train_size=480,
        test_size=140,
        purge_gap=1,
        val_frac=0.15,
    )
    splits_path = save_walk_forward_splits(
        folds,
        results_dir / "walk_forward_splits.json",
        target_col=target_col,
        dataset_rows=len(df),
    )

    print(f"\nSaved walk-forward splits to: {splits_path}")
    for f in folds:
        print(
            f"  Fold {f.fold}: train=[{f.train_start_date}..{f.train_end_date}] (n={f.n_train}, "
            f"fit={f.n_fit}, val={f.n_val}) | purge={f.purge_gap} | "
            f"test=[{f.test_start_date}..{f.test_end_date}] (n={f.n_test})"
        )

    model_names = [
        "majority_baseline",
        "prev_direction_baseline",
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lstm",
        "tabular_transformer",
        "tabular_ensemble",
    ]

    oof_frames: list[pd.DataFrame] = []
    val_soft_probs_all: list[np.ndarray] = []
    val_stack_probs_all: list[np.ndarray] = []
    val_y_all: list[np.ndarray] = []
    test_soft_probs_all: list[np.ndarray] = []
    test_stack_probs_all: list[np.ndarray] = []

    xgb_importances: list[np.ndarray] = []
    rf_importances: list[np.ndarray] = []

    final_artifacts: dict[str, Any] = {}

    for fold in folds:
        f_t0 = time.perf_counter()
        tr_idx = fold.train_idx
        fit_idx = fold.fit_idx
        val_idx = fold.val_idx
        te_idx = fold.test_idx

        # Scaler A: fit strictly on full train_idx (for non-early-stopped models)
        scaler_tr = StandardScaler()
        X_tr = scaler_tr.fit_transform(X[tr_idx])
        X_te_tr = scaler_tr.transform(X[te_idx])
        y_tr = y[tr_idx]

        # Scaler B: fit strictly on fit_idx (for early-stopped models & leak-free stacking)
        scaler_fit = StandardScaler()
        scaler_fit.fit(X[fit_idx])
        X_all_fit_scaled = scaler_fit.transform(X)
        X_fit = X_all_fit_scaled[fit_idx]
        X_val = X_all_fit_scaled[val_idx]
        X_te_fit = X_all_fit_scaled[te_idx]

        # 1. Majority baseline
        maj_prob = float(y_tr.mean())
        p_maj = np.full(len(te_idx), maj_prob, dtype=np.float64)

        # 2. Previous direction baseline
        p_prev = (ret_1d[te_idx] > 0.0).astype(np.float64)

        # 3. Logistic Regression
        logreg = LogisticRegression(C=0.1, max_iter=1000, random_state=SEED)
        logreg.fit(X_tr, y_tr)
        p_logreg = logreg.predict_proba(X_te_tr)[:, 1]

        # 4. Random Forest (full train_idx for test; fit_idx clone for leak-free val stacking)
        rf = RandomForestClassifier(
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=15,
            random_state=SEED,
            n_jobs=-1,
        )
        rf.fit(X_tr, y_tr)
        p_rf = rf.predict_proba(X_te_tr)[:, 1]
        rf_importances.append(rf.feature_importances_)

        rf_inner = RandomForestClassifier(
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=15,
            random_state=SEED,
            n_jobs=-1,
        )
        rf_inner.fit(X_fit, y[fit_idx])
        p_rf_val = rf_inner.predict_proba(X_val)[:, 1]

        # 5. XGBoost (early stopping on chronological val_idx)
        xgb = XGBClassifier(
            n_estimators=400,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            eval_metric="logloss",
            early_stopping_rounds=30,
            random_state=SEED,
            n_jobs=-1,
            tree_method="hist",
        )
        xgb.fit(
            X_fit,
            y[fit_idx],
            eval_set=[(X_val, y[val_idx])],
            verbose=False,
        )
        p_xgb_val = xgb.predict_proba(X_val)[:, 1]
        p_xgb = xgb.predict_proba(X_te_fit)[:, 1]
        xgb_importances.append(xgb.feature_importances_)

        # Build strictly backward-looking 20-day sequences for LSTM & TabularTransformer
        X_fit_seq, y_fit_seq, _ = build_sequences(X_all_fit_scaled, y, fit_idx, SEQ_LEN)
        X_val_seq, y_val_seq, val_seq_idx = build_sequences(X_all_fit_scaled, y, val_idx, SEQ_LEN)
        X_te_seq, _, te_seq_idx = build_sequences(X_all_fit_scaled, y, te_idx, SEQ_LEN)
        assert len(val_seq_idx) == len(val_idx), "All val rows must have full 20-day sequences"
        assert len(te_seq_idx) == len(te_idx), "All test rows must have full 20-day sequences"

        # 6. PyTorch CUDA LSTM
        lstm_kwargs = {
            "input_dim": len(feature_cols),
            "hidden_size": 64,
            "num_layers": 2,
            "dropout": 0.3,
        }
        lstm_model, p_lstm_val, p_lstm = train_sequence_model(
            TabularLSTM,
            lstm_kwargs,
            X_fit_seq,
            y_fit_seq,
            X_val_seq,
            y_val_seq,
            X_te_seq,
            device,
            seed=SEED + fold.fold,
        )

        # 7. PyTorch CUDA Tabular Transformer
        trans_kwargs = {
            "input_dim": len(feature_cols),
            "d_model": 64,
            "nhead": 4,
            "num_layers": 2,
            "dim_feedforward": 128,
            "dropout": 0.2,
            "max_seq_len": 64,
        }
        trans_model, p_trans_val, p_trans = train_sequence_model(
            TabularTransformer,
            trans_kwargs,
            X_fit_seq,
            y_fit_seq,
            X_val_seq,
            y_val_seq,
            X_te_seq,
            device,
            seed=SEED + 100 + fold.fold,
        )

        # 8. Ensemble candidates: Equal-weighted soft voting vs inner-val LogisticRegression stacking
        val_meta_X = np.column_stack([p_rf_val, p_xgb_val, p_lstm_val, p_trans_val])
        test_meta_X = np.column_stack([p_rf, p_xgb, p_lstm, p_trans])

        p_soft_val = val_meta_X.mean(axis=1)
        p_soft_test = test_meta_X.mean(axis=1)

        stack_lr = LogisticRegression(C=0.1, max_iter=500, random_state=SEED)
        stack_lr.fit(val_meta_X, y[val_idx])
        p_stack_val = stack_lr.predict_proba(val_meta_X)[:, 1]
        p_stack_test = stack_lr.predict_proba(test_meta_X)[:, 1]

        val_soft_probs_all.append(p_soft_val)
        val_stack_probs_all.append(p_stack_val)
        val_y_all.append(y[val_idx])
        test_soft_probs_all.append(p_soft_test)
        test_stack_probs_all.append(p_stack_test)

        fold_df = pd.DataFrame(
            {
                "date": df.loc[te_idx, "date"].values,
                "row_idx": te_idx,
                "fold": fold.fold,
                "regime_vol": df.loc[te_idx, "regime_vol"].values,
                "regime_trend": df.loc[te_idx, "regime_trend"].values,
                "fwd_ret_1d": df.loc[te_idx, "fwd_ret_1d"].values,
                "target_1d": y[te_idx],
                "prob_majority_baseline": p_maj,
                "prob_prev_direction_baseline": p_prev,
                "prob_logistic_regression": p_logreg,
                "prob_random_forest": p_rf,
                "prob_xgboost": p_xgb,
                "prob_lstm": p_lstm,
                "prob_tabular_transformer": p_trans,
                "prob_tabular_soft_vote": p_soft_test,
                "prob_tabular_stack": p_stack_test,
            }
        )
        oof_frames.append(fold_df)

        if fold.fold == len(folds):
            final_artifacts = {
                "scaler": scaler_tr,
                "scaler_fit": scaler_fit,
                "logreg": logreg,
                "rf": rf,
                "xgb": xgb,
                "lstm": lstm_model,
                "lstm_kwargs": lstm_kwargs,
                "tab_transformer": trans_model,
                "trans_kwargs": trans_kwargs,
            }

        print(
            f"  Completed Fold {fold.fold}/{len(folds)} in {time.perf_counter() - f_t0:.2f}s | "
            f"AUC -> LR={compute_classification_metrics(y[te_idx], p_logreg)['roc_auc']:.4f}, "
            f"RF={compute_classification_metrics(y[te_idx], p_rf)['roc_auc']:.4f}, "
            f"XGB={compute_classification_metrics(y[te_idx], p_xgb)['roc_auc']:.4f}, "
            f"LSTM={compute_classification_metrics(y[te_idx], p_lstm)['roc_auc']:.4f}, "
            f"Trans={compute_classification_metrics(y[te_idx], p_trans)['roc_auc']:.4f}"
        )

    oof_df = pd.concat(oof_frames, ignore_index=True)

    # Compare equal-weighted soft voting vs inner-val stacking strictly on OOF metrics & val behavior
    soft_oof_m = compute_classification_metrics(
        oof_df["target_1d"], oof_df["prob_tabular_soft_vote"]
    )
    stack_oof_m = compute_classification_metrics(
        oof_df["target_1d"], oof_df["prob_tabular_stack"]
    )
    print("\nEnsemble comparison (leak-free OOF):")
    print(
        f"  Equal-weighted Soft Vote : Acc={soft_oof_m['accuracy']:.4f}, "
        f"AUC={soft_oof_m['roc_auc']:.4f}, Brier={soft_oof_m['brier_score']:.4f}, ECE={soft_oof_m['ece']:.4f}"
    )
    print(
        f"  Inner-Val LogReg Stacking: Acc={stack_oof_m['accuracy']:.4f}, "
        f"AUC={stack_oof_m['roc_auc']:.4f}, Brier={stack_oof_m['brier_score']:.4f}, ECE={stack_oof_m['ece']:.4f}"
    )

    # Select cleaner zero-meta-overfitting ensemble: equal-weighted soft voting
    # (avoids fitting meta-weights on small 70-150 row validation tails)
    oof_df["prob_tabular_ensemble"] = oof_df["prob_tabular_soft_vote"]

    # Keep exact required columns in tabular_oof_predictions.parquet
    oof_cols = [
        "date",
        "row_idx",
        "fold",
        "regime_vol",
        "regime_trend",
        "fwd_ret_1d",
        "target_1d",
    ] + [f"prob_{m}" for m in model_names]
    oof_out = oof_df[oof_cols].copy()

    results_dir.mkdir(parents=True, exist_ok=True)
    oof_path = results_dir / "tabular_oof_predictions.parquet"
    oof_out.to_parquet(oof_path, index=False)

    # 2. Compute pooled + fold mean/std metrics for all 8 models
    metric_rows: list[dict[str, Any]] = []
    for m_name in model_names:
        col = f"prob_{m_name}"
        pooled = compute_classification_metrics(oof_out["target_1d"], oof_out[col])
        fold_metrics = [
            compute_classification_metrics(g["target_1d"], g[col])
            for _, g in oof_out.groupby("fold", sort=True)
        ]
        row: dict[str, Any] = {"model": m_name}
        row.update(pooled)
        for k in ["accuracy", "f1", "mcc", "roc_auc", "brier_score", "ece"]:
            vals = [fm[k] for fm in fold_metrics]
            row[f"{k}_fold_mean"] = float(np.nanmean(vals))
            row[f"{k}_fold_std"] = float(np.nanstd(vals, ddof=1))
        metric_rows.append(row)

    metrics_df = pd.DataFrame(metric_rows)
    metrics_path = results_dir / "tabular_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    # 3. Regime & fold breakdown for XGBoost, LSTM, TabularTransformer, TabularEnsemble
    regime_models = ["xgboost", "lstm", "tabular_transformer", "tabular_ensemble"]
    regime_rows: list[dict[str, Any]] = []
    for m_name in regime_models:
        col = f"prob_{m_name}"
        for fold_id, g in oof_out.groupby("fold", sort=True):
            m = compute_classification_metrics(g["target_1d"], g[col])
            regime_rows.append(
                {"model": m_name, "slice_type": "fold", "slice_value": f"fold_{fold_id}", **m}
            )
        for reg_col in ["regime_vol", "regime_trend"]:
            for reg_val, g in oof_out.groupby(reg_col, sort=True):
                m = compute_classification_metrics(g["target_1d"], g[col])
                regime_rows.append(
                    {"model": m_name, "slice_type": reg_col, "slice_value": str(reg_val), **m}
                )

    regime_df = pd.DataFrame(regime_rows)
    regime_path = results_dir / "tabular_regime_metrics.csv"
    regime_df.to_csv(regime_path, index=False)

    # 4. Save final-fold trained checkpoints & feature importances
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_artifacts["scaler"], checkpoint_dir / "scaler_final.joblib")
    joblib.dump(final_artifacts["logreg"], checkpoint_dir / "logreg_final.joblib")
    joblib.dump(final_artifacts["rf"], checkpoint_dir / "rf_final.joblib")
    final_artifacts["xgb"].save_model(str(checkpoint_dir / "xgb_final.json"))

    torch.save(
        {
            "state_dict": final_artifacts["lstm"].state_dict(),
            "model_kwargs": final_artifacts["lstm_kwargs"],
            "seq_len": SEQ_LEN,
            "feature_cols": feature_cols,
        },
        checkpoint_dir / "lstm_final.pt",
    )
    torch.save(
        {
            "state_dict": final_artifacts["tab_transformer"].state_dict(),
            "model_kwargs": final_artifacts["trans_kwargs"],
            "seq_len": SEQ_LEN,
            "feature_cols": feature_cols,
        },
        checkpoint_dir / "tab_transformer_final.pt",
    )

    xgb_imp_mean = np.mean(xgb_importances, axis=0)
    rf_imp_mean = np.mean(rf_importances, axis=0)
    imp_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "xgb_importance": xgb_imp_mean,
            "rf_importance": rf_imp_mean,
            "mean_importance": 0.5 * (xgb_imp_mean + rf_imp_mean),
        }
    ).sort_values("mean_importance", ascending=False, ignore_index=True)
    imp_path = checkpoint_dir / "tabular_feature_importance.csv"
    imp_df.to_csv(imp_path, index=False)

    # 5. Horizon Ablation (target_1d vs target_3d vs target_5d)
    print("\nRunning purged walk-forward horizon ablation (1d vs 3d vs 5d)...")
    ablation_df = run_horizon_ablation(df, feature_cols)
    ablation_path = results_dir / "horizon_ablation.csv"
    ablation_df.to_csv(ablation_path, index=False)

    wall_clock = time.perf_counter() - t0

    # 6. Log Phase 3 summary to SQLite
    best_idx = int(metrics_df["roc_auc"].idxmax())
    best_model = str(metrics_df.loc[best_idx, "model"])
    best_auc = float(metrics_df.loc[best_idx, "roc_auc"])

    log_id = log_phase3_benchmark(
        target_col=target_col,
        n_splits=len(folds),
        purge_gap=1,
        total_oof_samples=len(oof_out),
        device=f"{device} ({device_name})",
        wall_clock_seconds=wall_clock,
        best_model_by_auc=best_model,
        best_roc_auc=best_auc,
        metrics=metrics_df.to_dict(orient="records"),
        horizon_ablation=ablation_df.to_dict(orient="records"),
        db_path=db_path,
    )

    print("\n=== Phase 3 Summary Report ===")
    print(f"Total wall-clock time : {wall_clock:.2f}s")
    print(f"SQLite benchmark log  : id={log_id} ({db_path})")
    print(f"Best model by ROC-AUC : {best_model} ({best_auc:.4f})")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print("\n--- Pooled OOF Tabular Metrics (target_1d, n=700) ---")
    print(
        metrics_df[
            ["model", "accuracy", "precision", "recall", "f1", "mcc", "roc_auc", "brier_score", "ece"]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    print("\n--- Regime Breakdown (regime_vol & regime_trend) ---")
    reg_only = regime_df[regime_df["slice_type"] != "fold"]
    print(
        reg_only[
            ["model", "slice_type", "slice_value", "n_samples", "accuracy", "f1", "roc_auc", "brier_score"]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    print("\n--- Horizon Ablation (target_1d vs target_3d vs target_5d) ---")
    print(
        ablation_df[
            ["horizon", "purge_gap", "model", "accuracy", "f1", "mcc", "roc_auc", "brier_score", "ece"]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    print("\n--- Top 10 Most Important Features (5-Fold Mean XGB + RF) ---")
    print(imp_df.head(10).to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    return {
        "wall_clock_seconds": wall_clock,
        "log_id": log_id,
        "metrics_path": str(metrics_path),
        "oof_path": str(oof_path),
        "regime_path": str(regime_path),
        "ablation_path": str(ablation_path),
    }


if __name__ == "__main__":
    run_phase3()
