"""OptionEdge v4 Late-Fusion Modality-Expert Stacking (Strictly Zero-Leakage).

Replaces high-dimensional 43-feature early concatenation with clean Late-Fusion
Modality-Expert Stacking over 4 compact domain experts:
    - Expert 1: `price_only_v3`       (6 price/candle technicals)
    - Expert 2: `options_only_v3`     (9 Black-76 Greeks/IV/OI features)
    - Expert 3: `macro_only_v3`       (14 strictly lagged Global Macro + BankNifty features)
    - Expert 4: `option_edge_v3_net`  (Frozen ViT visual + Top-20 Options/Macro/Price net)

Inside each of the 5 purged walk-forward folds (`results/walk_forward_splits.json`):
    - Fits non-negative simplex weights (w >= 0, sum(w) = 1, L2 shrinkage toward uniform)
      STRICTLY on inner `val_idx` probabilities -> `option_edge_late_fusion_v4`.
    - Computes zero-parameter 50/50 OOF blend with `hybrid_fusion_v2` -> `option_edge_master_signal_v4`.
    - Also persists strictly OOF 5-day swing probabilities (`prob_swing_v3`, purge_gap=5)
      for downstream v4 institutional & NSE vertical-spread backtesting.

Outputs:
    - Updated `results/multimodal_oof_predictions.parquet`
    - Updated `results/ablation_metrics.csv` & `results/modality_ablation_v3.csv`
    - New `results/modality_fusion_weights_v4.csv` (fold-level & mean learned modality weights)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ensemble.fusion_v2 import DECISIVE_RET_1D, DECISIVE_RET_5D  # noqa: E402
from ensemble.fusion_v3 import (  # noqa: E402
    MACRO_V3_COLS,
    OPTIONS_V3_COLS,
    PRICE_V3_COLS,
    SEED,
    TOP20_V3_FEATURES,
    fit_v3_ensemble_fold,
    set_seed,
    train_option_edge_v3_net_fold,
)
from features.hog_vit import (  # noqa: E402
    HOG_OUT_PATH,
    VIT_OUT_PATH,
    fit_transform_visual_pca,
)
from models.walk_forward import (  # noqa: E402
    compute_classification_metrics,
    generate_purged_walk_forward_splits,
    load_walk_forward_splits,
)

DATASET_PATH = PROJECT_ROOT / "features" / "dataset.parquet"
SPLITS_PATH = PROJECT_ROOT / "results" / "walk_forward_splits.json"
OOF_PATH = PROJECT_ROOT / "results" / "multimodal_oof_predictions.parquet"
RESULTS_DIR = PROJECT_ROOT / "results"


def fit_simplex_meta_weights(
    P_val: np.ndarray,
    y_val: np.ndarray,
    *,
    l2_shrinkage: float = 0.08,
    min_weight: float = 0.08,
) -> np.ndarray:
    """Fit non-negative simplex weights strictly on val_idx minimizing regularized LogLoss + Brier.

    Enforces w >= min_weight, sum(w) = 1, and L2 shrinkage toward uniform weights so
    all 4 modalities contribute cleanly without overfitting small validation tails.
    """
    n_experts = P_val.shape[1]
    uniform = np.full(n_experts, 1.0 / n_experts, dtype=np.float64)
    y = np.asarray(y_val, dtype=np.float64)
    P = np.clip(np.asarray(P_val, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    def _obj(w: np.ndarray) -> float:
        p_blend = np.clip(P @ w, 1e-6, 1.0 - 1e-6)
        bce = -np.mean(y * np.log(p_blend) + (1.0 - y) * np.log(1.0 - p_blend))
        brier = np.mean((p_blend - y) ** 2)
        reg = l2_shrinkage * float(np.sum((w - uniform) ** 2))
        return float(0.5 * bce + 0.5 * brier + reg)

    res = minimize(
        _obj,
        x0=uniform,
        method="SLSQP",
        bounds=[(min_weight, 1.0 - min_weight * (n_experts - 1))] * n_experts,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
    )
    w_opt = np.clip(res.x, min_weight, 1.0)
    return w_opt / np.sum(w_opt)


def run_fusion_v4() -> dict[str, Any]:
    """Run v4 Late-Fusion Modality-Expert Stacking + persist OOF 5-day swing signal."""
    t0 = time.perf_counter()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== OptionEdge v4: Late-Fusion Modality-Expert Stacking (device={device}) ===")

    df = pd.read_parquet(DATASET_PATH).sort_values("date", ascending=True).reset_index(drop=True)
    folds_1d = load_walk_forward_splits(SPLITS_PATH)
    oof = pd.read_parquet(OOF_PATH)

    vit_embs = np.load(VIT_OUT_PATH).astype(np.float32)
    hog_feats = np.load(HOG_OUT_PATH).astype(np.float32)

    X_price = df[PRICE_V3_COLS].to_numpy(dtype=np.float64)
    X_opts = df[OPTIONS_V3_COLS].to_numpy(dtype=np.float64)
    X_macro = df[MACRO_V3_COLS].to_numpy(dtype=np.float64)
    X_top20 = df[TOP20_V3_FEATURES].to_numpy(dtype=np.float64)

    y_1d = df["target_1d"].to_numpy(dtype=np.int64)
    fwd_1d = df["fwd_ret_1d"].to_numpy(dtype=np.float64)

    expert_names = [
        "price_only_v3",
        "options_only_v3",
        "macro_only_v3",
        "option_edge_v3_net",
    ]

    late_v4_probs: list[np.ndarray] = []
    weight_rows: list[dict[str, Any]] = []

    for fold in folds_1d:
        p_pr_val, p_pr_test = fit_v3_ensemble_fold(
            X_price, y_1d, fold, decisive_fwd_ret=fwd_1d, decisive_thresh=DECISIVE_RET_1D
        )
        p_op_val, p_op_test = fit_v3_ensemble_fold(
            X_opts, y_1d, fold, decisive_fwd_ret=fwd_1d, decisive_thresh=DECISIVE_RET_1D
        )
        p_ma_val, p_ma_test = fit_v3_ensemble_fold(
            X_macro, y_1d, fold, decisive_fwd_ret=fwd_1d, decisive_thresh=DECISIVE_RET_1D
        )
        _, _, p_net_val, p_net_test = train_option_edge_v3_net_fold(
            vit_embs, X_top20, y_1d, fwd_1d, fold, device, seed=SEED + fold.fold
        )

        P_val = np.column_stack([p_pr_val, p_op_val, p_ma_val, p_net_val])
        P_test = np.column_stack([p_pr_test, p_op_test, p_ma_test, p_net_test])

        # Fit non-negative simplex meta-weights strictly on val_idx
        w_fold = fit_simplex_meta_weights(P_val, y_1d[fold.val_idx])
        p_late_test = np.clip(P_test @ w_fold, 1e-6, 1.0 - 1e-6)
        late_v4_probs.append(p_late_test)

        weight_rows.append(
            {
                "fold": fold.fold,
                **{name: round(float(w_fold[i]), 4) for i, name in enumerate(expert_names)},
            }
        )

        m = compute_classification_metrics(y_1d[fold.test_idx], p_late_test)
        print(
            f"  Fold {fold.fold}/5 | LateFusionV4 Acc={m['accuracy']:.4f} F1={m['f1']:.4f} "
            f"AUC={m['roc_auc']:.4f} Brier={m['brier_score']:.4f} | "
            f"weights=[Pr:{w_fold[0]:.2f}, Opt:{w_fold[1]:.2f}, Mac:{w_fold[2]:.2f}, ViTNet:{w_fold[3]:.2f}]"
        )

    # Also compute & persist strictly OOF 5-day swing probabilities (`prob_swing_v3`, purge_gap=5)
    print("\nComputing strictly OOF 5-day swing probabilities (`prob_swing_v3`, purge_gap=5)...")
    y_5d = df["target_5d"].to_numpy(dtype=np.int64)
    fwd_5d = df["fwd_ret_5d"].to_numpy(dtype=np.float64)
    folds_5d = generate_purged_walk_forward_splits(
        df["date"], n_splits=5, min_train_size=480, test_size=140, purge_gap=5, val_frac=0.15
    )
    swing_oof_list: list[np.ndarray] = []
    for fold in folds_5d:
        vit_p12, hog_p8 = fit_transform_visual_pca(
            vit_embs, hog_feats, fold.fit_idx, vit_dim=12, hog_dim=8, seed=SEED
        )
        X_full_5d = np.hstack([X_opts, X_price, X_macro, vit_p12, hog_p8])
        _, p_sw = fit_v3_ensemble_fold(
            X_full_5d, y_5d, fold, decisive_fwd_ret=fwd_5d, decisive_thresh=DECISIVE_RET_5D
        )
        swing_oof_list.append(p_sw)

    # Assemble v4 OOF columns & save multimodal_oof_predictions.parquet
    p_late_all = np.concatenate(late_v4_probs)
    p_master_all = 0.50 * p_late_all + 0.50 * oof["prob_hybrid_fusion_v2"].to_numpy(dtype=np.float64)
    p_swing_all = np.concatenate(swing_oof_list)

    oof["prob_option_edge_late_fusion_v4"] = p_late_all
    oof["prob_option_edge_master_signal_v4"] = p_master_all
    oof["prob_swing_v3"] = p_swing_all
    assert int(oof.isna().sum().sum()) == 0
    oof.to_parquet(OOF_PATH, index=False)

    # Save learned modality fusion weights table (per-fold + 5-fold mean)
    weights_df = pd.DataFrame(weight_rows)
    mean_row = {"fold": "mean", **{c: round(float(weights_df[c].mean()), 4) for c in expert_names}}
    weights_out = pd.concat([weights_df, pd.DataFrame([mean_row])], ignore_index=True)
    weights_out.to_csv(RESULTS_DIR / "modality_fusion_weights_v4.csv", index=False)

    # Update results/modality_ablation_v3.csv with the two v4 late-fusion rows
    mod_ab_path = RESULTS_DIR / "modality_ablation_v3.csv"
    mod_ab = pd.read_csv(mod_ab_path)
    mod_ab = mod_ab[
        ~mod_ab["model"].isin(["option_edge_late_fusion_v4", "option_edge_master_signal_v4"])
    ]
    new_mod_rows = []
    for key, col, desc in [
        (
            "option_edge_late_fusion_v4",
            "prob_option_edge_late_fusion_v4",
            "v4 Late-Fusion Modality-Expert Stacking (Simplex val_idx weights)",
        ),
        (
            "option_edge_master_signal_v4",
            "prob_option_edge_master_signal_v4",
            "v4 Master Signal (50/50 Blend: Late-Fusion v4 + Hybrid Fusion v2)",
        ),
    ]:
        p_vec = oof[col].to_numpy(dtype=np.float64)
        pooled = compute_classification_metrics(oof["target_1d"], p_vec)
        fold_accs = [
            compute_classification_metrics(
                oof.loc[oof["fold"] == k, "target_1d"], p_vec[oof["fold"].values == k]
            )["accuracy"]
            for k in range(1, 6)
        ]
        new_mod_rows.append(
            {
                "model": key,
                "modality_description": desc,
                **pooled,
                "accuracy_fold_mean": float(np.mean(fold_accs)),
                "accuracy_fold_std": float(np.std(fold_accs, ddof=1)),
            }
        )
    mod_ab_updated = pd.concat([mod_ab, pd.DataFrame(new_mod_rows)], ignore_index=True)
    mod_ab_updated.to_csv(mod_ab_path, index=False)

    # Update master results/ablation_metrics.csv
    ab_path = RESULTS_DIR / "ablation_metrics.csv"
    ab_df = pd.read_csv(ab_path)
    ab_df = ab_df[
        ~ab_df["model"].isin(["option_edge_late_fusion_v4", "option_edge_master_signal_v4"])
    ]
    new_ab_rows = []
    for m_name in ["option_edge_late_fusion_v4", "option_edge_master_signal_v4"]:
        col = f"prob_{m_name}"
        pooled = compute_classification_metrics(oof["target_1d"], oof[col])
        fold_ms = [
            compute_classification_metrics(g["target_1d"], g[col])
            for _, g in oof.groupby("fold", sort=True)
        ]
        new_ab_rows.append(
            {
                "modality": "multimodal_v4",
                "model": m_name,
                **pooled,
                "accuracy_fold_mean": float(np.mean([fm["accuracy"] for fm in fold_ms])),
                "accuracy_fold_std": float(np.std([fm["accuracy"] for fm in fold_ms], ddof=1)),
                "roc_auc_fold_mean": float(np.nanmean([fm["roc_auc"] for fm in fold_ms])),
                "roc_auc_fold_std": float(np.nanstd([fm["roc_auc"] for fm in fold_ms], ddof=1)),
            }
        )
    ab_updated = pd.concat([ab_df, pd.DataFrame(new_ab_rows)], ignore_index=True)
    ab_updated.to_csv(ab_path, index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 240)
    print(f"\n=== OptionEdge v4 Late-Fusion Complete in {time.perf_counter() - t0:.2f}s ===")
    print("\n--- Learned 4-Modality Simplex Weights (Strictly Fit on Inner val_idx) ---")
    print(weights_out.to_string(index=False))

    print("\n--- Updated Task A Modality Ablation (results/modality_ablation_v3.csv, n=700 OOF) ---")
    print(
        mod_ab_updated[
            ["model", "accuracy", "f1", "mcc", "roc_auc", "brier_score", "ece", "accuracy_fold_std"]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    return {
        "weights_df": weights_out,
        "mod_ab_updated": mod_ab_updated,
        "ab_updated": ab_updated,
    }


if __name__ == "__main__":
    run_fusion_v4()
