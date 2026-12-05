"""Step A2 (Part 1): Frozen-Hyperparameter BANKNIFTY Multi-Task & 4-Modality Pipeline.

Zero hyperparameter retuning — applies the EXACT same frozen v2/v3/v4 architectures,
regularization, seeds, 5 purged walk-forward split indices (`results/walk_forward_splits.json`,
700 OOF days: 2024-01-16 -> 2026-11-25), and strict fold isolation to BANKNIFTY:
  - Task A (1d Direction, purge=1):
      * Baselines: `majority_baseline`, `prev_direction_baseline`
      * 4 Domain Experts: `price_only_v3`, `options_only_v3`, `macro_only_v3`, `option_edge_v3_net`
      * Visual-only: `visual_hog_vit_v3` (also aliased as `vit_only` in regime/stat parity)
      * Compact Fusion: `hybrid_fusion_v2` (ViT PCA-10 + Top-15 LogReg/XGB blend)
      * Early Concat: `hybrid_fusion_v3` (for apples-to-apples DM/McNemar comparison)
      * Late Fusion: `option_edge_late_fusion_v4` (inner-val_idx simplex weights)
      * Master Signal: `option_edge_master_signal_v4` (50/50 Late-Fusion v4 + Hybrid Fusion v2)
  - Task B (Weekly Trend Regime, `target_trend_next`, purge=1):
      * `trend_fusion_v3` vs `persistence_baseline` & `majority_baseline` + Reversal F1
  - Task C (5-Day Significant Breakouts, `target_5d`, purge=5):
      * `swing_fusion_v3` on all 700 OOF days & `is_big_move_5d == True` (`|fwd_ret_5d| >= 1.0%`)

All artifacts strictly isolated under `models/checkpoints/banknifty/` and `results/banknifty/`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ensemble.fusion_v2 import (  # noqa: E402
    DECISIVE_RET_1D,
    DECISIVE_RET_5D,
    PCA_COMPONENTS,
    TOP15_FEATURES,
    _logit,
    _sigmoid,
    fit_monotonic_platt,
)
from ensemble.fusion_v3 import (  # noqa: E402
    SEED,
    fit_v3_ensemble_fold,
    set_seed,
    train_option_edge_v3_net_fold,
)
from ensemble.fusion_v4 import fit_simplex_meta_weights  # noqa: E402
from features.hog_vit import fit_transform_visual_pca  # noqa: E402
from models.multimodal_architectures import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from models.walk_forward import (  # noqa: E402
    compute_classification_metrics,
    generate_purged_walk_forward_splits,
    load_walk_forward_splits,
)

BN_DATASET_PATH = PROJECT_ROOT / "features" / "banknifty_dataset.parquet"
BN_CONFIG_PATH = PROJECT_ROOT / "features" / "banknifty_feature_config.json"
BN_HOG_PATH = PROJECT_ROOT / "features" / "banknifty_hog_features.npy"
BN_VIT_PATH = PROJECT_ROOT / "features" / "banknifty_vit_embeddings.npy"
SPLITS_PATH = PROJECT_ROOT / "results" / "walk_forward_splits.json"

BN_CKPT_DIR = PROJECT_ROOT / "models" / "checkpoints" / "banknifty"
BN_RESULTS_DIR = PROJECT_ROOT / "results" / "banknifty"


def _fit_hybrid_fusion_v2_fold(
    vit_embs: np.ndarray,
    X_top15: np.ndarray,
    y_1d: np.ndarray,
    fwd_1d: np.ndarray,
    fold,
) -> np.ndarray:
    """Frozen v2 compact fusion: ViT PCA(10) + Top-15 -> LogReg(C=0.05) + XGB(depth=2) blend."""
    # Fit ViT PCA(10) strictly on fold.fit_idx
    v_sc = StandardScaler().fit(vit_embs[fold.fit_idx])
    v_pca = PCA(n_components=PCA_COMPONENTS, random_state=SEED).fit(v_sc.transform(vit_embs[fold.fit_idx]))
    X_vis10 = v_pca.transform(v_sc.transform(vit_embs))

    t_sc = StandardScaler().fit(X_top15[fold.fit_idx])
    X_tab15 = t_sc.transform(X_top15)
    X_comb = np.hstack([X_tab15, X_vis10])

    dec_mask = np.abs(fwd_1d[fold.fit_idx]) >= DECISIVE_RET_1D
    fit_use = fold.fit_idx[dec_mask]

    X_fit, y_fit = X_comb[fit_use], y_1d[fit_use]
    X_val, y_val = X_comb[fold.val_idx], y_1d[fold.val_idx]
    X_test = X_comb[fold.test_idx]

    recency_w = np.linspace(0.6, 1.4, len(fit_use), dtype=np.float64)
    recency_w = recency_w / recency_w.mean()
    pos_ratio = float((y_fit == 0).sum() / max((y_fit == 1).sum(), 1))
    sample_w = np.where(y_fit == 1, recency_w * pos_ratio, recency_w)

    lr = LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=SEED)
    lr.fit(X_fit, y_fit)
    p_lr_val = lr.predict_proba(X_val)[:, 1]
    p_lr_test = lr.predict_proba(X_test)[:, 1]

    xgb = XGBClassifier(
        max_depth=2,
        n_estimators=200,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_lambda=5.0,
        eval_metric="logloss",
        early_stopping_rounds=25,
        random_state=SEED,
        n_jobs=-1,
        tree_method="hist",
    )
    xgb.fit(X_fit, y_fit, sample_weight=sample_w, eval_set=[(X_val, y_val)], verbose=False)
    p_xgb_val = xgb.predict_proba(X_val)[:, 1]
    p_xgb_test = xgb.predict_proba(X_test)[:, 1]

    raw_val = _logit(0.50 * p_lr_val + 0.50 * p_xgb_val)
    raw_test = _logit(0.50 * p_lr_test + 0.50 * p_xgb_test)
    a, b = fit_monotonic_platt(raw_val, y_val)
    return _sigmoid(a * raw_test + b)


def run_banknifty_pipeline() -> dict[str, Any]:
    """Execute full frozen-hyperparameter Bank Nifty training & OOF evaluation."""
    t0 = time.perf_counter()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== Step A2 (1/4): BANKNIFTY Multi-Task & 4-Modality Pipeline ({device} | {device_name}) ===")

    df = pd.read_parquet(BN_DATASET_PATH).sort_values("date", ascending=True).reset_index(drop=True)
    cfg = json.loads(BN_CONFIG_PATH.read_text(encoding="utf-8"))
    folds_1d = load_walk_forward_splits(SPLITS_PATH)

    vit_embs = np.load(BN_VIT_PATH).astype(np.float32)
    hog_feats = np.load(BN_HOG_PATH).astype(np.float32)
    assert len(df) == len(vit_embs) == len(hog_feats) == 1190

    price_cols = list(cfg["price_features"])
    options_cols = list(cfg["options_features"])
    macro_cols = list(cfg["macro_features"])
    top20_cols = list(cfg["top20_feature_cols"])

    X_price = df[price_cols].to_numpy(dtype=np.float64)
    X_opts = df[options_cols].to_numpy(dtype=np.float64)
    X_macro = df[macro_cols].to_numpy(dtype=np.float64)
    X_top20 = df[top20_cols].to_numpy(dtype=np.float64)
    X_top15 = df[TOP15_FEATURES].to_numpy(dtype=np.float64)
    X_trend_ctx = df[["ema_5_15_spread", "prev_trend_state"]].to_numpy(dtype=np.float64)

    y_1d = df["target_1d"].to_numpy(dtype=np.int64)
    fwd_1d = df["fwd_ret_1d"].to_numpy(dtype=np.float64)
    y_trend = df["target_trend_next"].to_numpy(dtype=np.int64)
    prev_trend = df["prev_trend_state"].to_numpy(dtype=np.int64)
    prev_dir_feat = (df["ret_1d"].to_numpy(dtype=np.float64) > 0.0).astype(np.float64)

    expert_names = ["price_only_v3", "options_only_v3", "macro_only_v3", "option_edge_v3_net"]

    oof_chunks: list[pd.DataFrame] = []
    weight_rows: list[dict[str, Any]] = []
    final_v3_model = None
    final_v3_scaler = None

    for fold in folds_1d:
        te = fold.test_idx

        # Fold-isolated PCA(12) on ViT + PCA(8) on HOG strictly on fit_idx
        vit_p12, hog_p8 = fit_transform_visual_pca(
            vit_embs, hog_feats, fold.fit_idx, vit_dim=12, hog_dim=8, seed=SEED
        )
        X_vis = np.hstack([vit_p12, hog_p8])
        X_full_4mod = np.hstack([X_opts, X_price, X_macro, X_vis])

        # Task A: Baselines
        p_maj = np.full(len(te), float(y_1d[fold.train_idx].mean()), dtype=np.float64)
        p_prev = prev_dir_feat[te]

        # Task A: 4 Domain Experts + Visual-only + Early Concat v3 + Compact Fusion v2
        p_pr_val, p_pr_test = fit_v3_ensemble_fold(
            X_price, y_1d, fold, decisive_fwd_ret=fwd_1d, decisive_thresh=DECISIVE_RET_1D
        )
        p_op_val, p_op_test = fit_v3_ensemble_fold(
            X_opts, y_1d, fold, decisive_fwd_ret=fwd_1d, decisive_thresh=DECISIVE_RET_1D
        )
        p_ma_val, p_ma_test = fit_v3_ensemble_fold(
            X_macro, y_1d, fold, decisive_fwd_ret=fwd_1d, decisive_thresh=DECISIVE_RET_1D
        )
        _, p_vis_test = fit_v3_ensemble_fold(
            X_vis, y_1d, fold, decisive_fwd_ret=fwd_1d, decisive_thresh=DECISIVE_RET_1D
        )
        p_4mod_val, p_4mod_test = fit_v3_ensemble_fold(
            X_full_4mod, y_1d, fold, decisive_fwd_ret=fwd_1d, decisive_thresh=DECISIVE_RET_1D
        )
        v3_net, v3_scaler, p_net_val, p_net_test = train_option_edge_v3_net_fold(
            vit_embs, X_top20, y_1d, fwd_1d, fold, device, seed=SEED + fold.fold
        )

        # v3 early-concat hybrid
        raw_hyb3_val = _logit(0.70 * p_4mod_val + 0.30 * p_net_val)
        raw_hyb3_test = _logit(0.70 * p_4mod_test + 0.30 * p_net_test)
        a_h3, b_h3 = fit_monotonic_platt(raw_hyb3_val, y_1d[fold.val_idx])
        p_hyb3_test = _sigmoid(a_h3 * raw_hyb3_test + b_h3)

        # v2 compact hybrid
        p_hyb2_test = _fit_hybrid_fusion_v2_fold(vit_embs, X_top15, y_1d, fwd_1d, fold)

        # v4 Late-Fusion Simplex Stacking strictly fit on val_idx
        P_val = np.column_stack([p_pr_val, p_op_val, p_ma_val, p_net_val])
        P_test = np.column_stack([p_pr_test, p_op_test, p_ma_test, p_net_test])
        w_fold = fit_simplex_meta_weights(P_val, y_1d[fold.val_idx])
        p_late4_test = np.clip(P_test @ w_fold, 1e-6, 1.0 - 1e-6)
        p_master4_test = 0.50 * p_late4_test + 0.50 * p_hyb2_test

        weight_rows.append(
            {"fold": fold.fold, **{name: round(float(w_fold[i]), 4) for i, name in enumerate(expert_names)}}
        )

        # Task B: Weekly Trend Regime (purge=1)
        X_trend_full = np.hstack([X_trend_ctx, X_opts, X_price, X_macro, X_vis])
        _, p_tr_test = fit_v3_ensemble_fold(X_trend_full, y_trend, fold, decisive_fwd_ret=None, decisive_thresh=0.0)
        p_tr_maj = np.full(len(te), float(y_trend[fold.train_idx].mean()), dtype=np.float64)

        chunk = pd.DataFrame(
            {
                "date": df.loc[te, "date"].values,
                "row_idx": te,
                "fold": fold.fold,
                "regime_vol": df.loc[te, "regime_vol"].values,
                "regime_trend": df.loc[te, "regime_trend"].values,
                "fwd_ret_1d": fwd_1d[te],
                "target_1d": y_1d[te],
                "prob_majority_baseline": p_maj,
                "prob_prev_direction_baseline": p_prev,
                "prob_price_only_v3": p_pr_test,
                "prob_options_only_v3": p_op_test,
                "prob_macro_only_v3": p_ma_test,
                "prob_visual_hog_vit_v3": p_vis_test,
                "prob_vit_only": p_vis_test,
                "prob_option_edge_v3_net": p_net_test,
                "prob_hybrid_fusion_v2": p_hyb2_test,
                "prob_hybrid_fusion_v3": p_hyb3_test,
                "prob_option_edge_late_fusion_v4": p_late4_test,
                "prob_option_edge_master_signal_v4": p_master4_test,
                "prob_trend_v3": p_tr_test,
                "prob_trend_majority": p_tr_maj,
                "target_trend_next": y_trend[te],
                "prev_trend_state": prev_trend[te],
            }
        )
        oof_chunks.append(chunk)

        m_v4 = compute_classification_metrics(y_1d[te], p_late4_test)
        m_net = compute_classification_metrics(y_1d[te], p_net_test)
        m_tr = compute_classification_metrics(y_trend[te], p_tr_test)
        print(
            f"  Fold {fold.fold}/5 | LateV4 Acc={m_v4['accuracy']:.4f} AUC={m_v4['roc_auc']:.4f} | "
            f"V3Net Acc={m_net['accuracy']:.4f} F1={m_net['f1']:.4f} | "
            f"TrendV3 Acc={m_tr['accuracy']:.4f} AUC={m_tr['roc_auc']:.4f} | "
            f"w=[Pr:{w_fold[0]:.2f}, Opt:{w_fold[1]:.2f}, Mac:{w_fold[2]:.2f}, ViT:{w_fold[3]:.2f}]",
            flush=True,
        )

        if fold.fold == len(folds_1d):
            final_v3_model = v3_net
            final_v3_scaler = v3_scaler

    # Save Fold-5 Bank Nifty OptionEdgeV3Net checkpoint + 20-feature scaler
    assert final_v3_model is not None and final_v3_scaler is not None
    BN_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = BN_CKPT_DIR / "multimodal_fusion_final.pt"
    scaler_path = BN_CKPT_DIR / "fusion_scaler_v3.joblib"
    torch.save(
        {
            "arch": "OptionEdgeV3Net",
            "asset": "BANKNIFTY",
            "state_dict": {k: v.detach().cpu() for k, v in final_v3_model.state_dict().items()},
            "model_kwargs": {"tabular_dim": len(top20_cols), "pretrained": False},
            "feature_cols": top20_cols,
            "chart_dir": "charts/banknifty_w30_plain",
            "backbone": "vit_tiny_patch16_224",
            "imagenet_mean": IMAGENET_MEAN,
            "imagenet_std": IMAGENET_STD,
        },
        ckpt_path,
    )
    joblib.dump(final_v3_scaler, scaler_path)
    print(f"Saved Fold-5 BANKNIFTY checkpoint : {ckpt_path}")
    print(f"Saved Fold-5 BANKNIFTY scaler     : {scaler_path}")

    # Task C: 5-Day Significant Breakouts (purge_gap=5)
    print("\n--- TASK C: 5-Day Significant Breakouts (target_5d, purge_gap=5) ---")
    y_5d = df["target_5d"].to_numpy(dtype=np.int64)
    fwd_5d = df["fwd_ret_5d"].to_numpy(dtype=np.float64)
    big_5d = df["is_big_move_5d"].to_numpy(dtype=bool)
    folds_5d = generate_purged_walk_forward_splits(
        df["date"], n_splits=5, min_train_size=480, test_size=140, purge_gap=5, val_frac=0.15
    )
    swing_oof_list: list[np.ndarray] = []
    swing_maj_list: list[np.ndarray] = []
    swing_y_list: list[np.ndarray] = []
    swing_big_list: list[np.ndarray] = []
    for fold in folds_5d:
        vit_p12, hog_p8 = fit_transform_visual_pca(
            vit_embs, hog_feats, fold.fit_idx, vit_dim=12, hog_dim=8, seed=SEED
        )
        X_full_5d = np.hstack([X_opts, X_price, X_macro, vit_p12, hog_p8])
        _, p_sw = fit_v3_ensemble_fold(
            X_full_5d, y_5d, fold, decisive_fwd_ret=fwd_5d, decisive_thresh=DECISIVE_RET_5D
        )
        swing_oof_list.append(p_sw)
        swing_maj_list.append(np.full(len(fold.test_idx), float(y_5d[fold.train_idx].mean()), dtype=np.float64))
        swing_y_list.append(y_5d[fold.test_idx])
        swing_big_list.append(big_5d[fold.test_idx])

    p_swing_all = np.concatenate(swing_oof_list)
    p_swing_maj = np.concatenate(swing_maj_list)
    y_5d_all = np.concatenate(swing_y_list)
    big_all = np.concatenate(swing_big_list)

    oof = pd.concat(oof_chunks, ignore_index=True)
    oof["prob_swing_v3"] = p_swing_all
    assert len(oof) == 700 and int(oof.isna().sum().sum()) == 0

    BN_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(BN_RESULTS_DIR / "multimodal_oof_predictions.parquet", index=False)

    # Save learned 4-modality simplex weights
    w_df = pd.DataFrame(weight_rows)
    mean_row = {"fold": "mean", **{c: round(float(w_df[c].mean()), 4) for c in expert_names}}
    w_out = pd.concat([w_df, pd.DataFrame([mean_row])], ignore_index=True)
    w_out.to_csv(BN_RESULTS_DIR / "modality_fusion_weights_v4.csv", index=False)

    # Save Task A modality ablation (`modality_ablation_v3.csv`) & master `ablation_metrics.csv`
    mod_specs = [
        ("price_only_v3", "Price Technicals Only (6 features)"),
        ("options_only_v3", "Black-76 Options Microstructure Only (9 features)"),
        ("macro_only_v3", "Global Macro + NIFTY 50 Lead-Lag Only (14 features)"),
        ("visual_hog_vit_v3", "Visual Only: ViT (PCA-12) + HOG (PCA-8)"),
        ("option_edge_v3_net", "ONNX Neural Net: Frozen ViT + Top-20 Options/Macro/Price"),
        ("hybrid_fusion_v3", "Full 4-Modality Early Concat (ViT + HOG + Options + Macro/Price)"),
        ("option_edge_late_fusion_v4", "v4 Late-Fusion Modality-Expert Stacking (Simplex val_idx weights)"),
        ("option_edge_master_signal_v4", "v4 Master Signal (50/50 Blend: Late-Fusion v4 + Hybrid Fusion v2)"),
    ]
    mod_rows = []
    for key, desc in mod_specs:
        col = f"prob_{key}"
        p_vec = oof[col].to_numpy(dtype=np.float64)
        pooled = compute_classification_metrics(oof["target_1d"], p_vec)
        fold_accs = [
            compute_classification_metrics(
                oof.loc[oof["fold"] == k, "target_1d"], p_vec[oof["fold"].values == k]
            )["accuracy"]
            for k in range(1, 6)
        ]
        mod_rows.append(
            {
                "model": key,
                "modality_description": desc,
                **pooled,
                "accuracy_fold_mean": float(np.mean(fold_accs)),
                "accuracy_fold_std": float(np.std(fold_accs, ddof=1)),
            }
        )
    mod_df = pd.DataFrame(mod_rows)
    mod_df.to_csv(BN_RESULTS_DIR / "modality_ablation_v3.csv", index=False)

    master_specs = [
        ("majority_baseline", "baseline"),
        ("prev_direction_baseline", "baseline"),
        ("price_only_v3", "single_modality"),
        ("options_only_v3", "single_modality"),
        ("macro_only_v3", "single_modality"),
        ("visual_hog_vit_v3", "visual_only"),
        ("hybrid_fusion_v2", "multimodal_v2"),
        ("option_edge_v3_net", "multimodal_v3"),
        ("hybrid_fusion_v3", "multimodal_v3"),
        ("option_edge_late_fusion_v4", "multimodal_v4"),
        ("option_edge_master_signal_v4", "multimodal_v4"),
    ]
    ab_rows = []
    for m_name, mod_tag in master_specs:
        col = f"prob_{m_name}"
        pooled = compute_classification_metrics(oof["target_1d"], oof[col])
        fold_ms = [compute_classification_metrics(g["target_1d"], g[col]) for _, g in oof.groupby("fold", sort=True)]
        ab_rows.append(
            {
                "modality": mod_tag,
                "model": m_name,
                **pooled,
                "accuracy_fold_mean": float(np.mean([fm["accuracy"] for fm in fold_ms])),
                "accuracy_fold_std": float(np.std([fm["accuracy"] for fm in fold_ms], ddof=1)),
                "roc_auc_fold_mean": float(np.nanmean([fm["roc_auc"] for fm in fold_ms])),
                "roc_auc_fold_std": float(np.nanstd([fm["roc_auc"] for fm in fold_ms], ddof=1)),
            }
        )
    ab_df = pd.DataFrame(ab_rows)
    ab_df.to_csv(BN_RESULTS_DIR / "ablation_metrics.csv", index=False)

    # Save Task B: trend_regime_metrics.csv
    yt_all = oof["target_trend_next"].to_numpy(dtype=np.int64)
    pt_prev = oof["prev_trend_state"].to_numpy(dtype=np.int64)
    rev_mask = yt_all != pt_prev
    rev_n = int(rev_mask.sum())
    trend_rows = []
    for name, probs in [
        ("majority_baseline", oof["prob_trend_majority"].to_numpy(dtype=np.float64)),
        ("persistence_baseline", pt_prev.astype(np.float64)),
        ("trend_fusion_v3", oof["prob_trend_v3"].to_numpy(dtype=np.float64)),
    ]:
        m_all = compute_classification_metrics(yt_all, probs)
        preds = (probs >= 0.5).astype(np.int64)
        rev_acc = float((preds[rev_mask] == yt_all[rev_mask]).mean()) if rev_n > 0 else 0.0
        rev_macro_f1 = float(f1_score(yt_all[rev_mask], preds[rev_mask], average="macro", zero_division=0)) if rev_n > 0 else 0.0
        pred_rev = (preds != pt_prev).astype(np.int64)
        true_rev = rev_mask.astype(np.int64)
        rev_trig_f1 = float(f1_score(true_rev, pred_rev, zero_division=0))
        trend_rows.append(
            {
                "model": name,
                **m_all,
                "reversal_days": rev_n,
                "reversal_accuracy": round(rev_acc, 4),
                "reversal_macro_f1": round(rev_macro_f1, 4),
                "reversal_trigger_f1": round(rev_trig_f1, 4),
            }
        )
    trend_df = pd.DataFrame(trend_rows)
    trend_df.to_csv(BN_RESULTS_DIR / "trend_regime_metrics.csv", index=False)

    # Save Task C: breakout_metrics.csv
    hc_mask = big_all & (np.abs(p_swing_all - 0.5) >= 0.05)
    breakout_rows = []
    for mod_n, sub_lbl, msk, p_arr in [
        ("majority_baseline_5d", "All OOF days (100%)", np.ones(len(y_5d_all), dtype=bool), p_swing_maj),
        ("swing_fusion_v3", "All OOF days (100%)", np.ones(len(y_5d_all), dtype=bool), p_swing_all),
        ("swing_fusion_v3", "Significant Swings (|fwd_ret_5d| >= 1.0%)", big_all, p_swing_all),
        (
            "swing_fusion_v3",
            "High-Conviction Significant Swings (|p-0.5|>=0.05 & |ret_5d|>=1%)",
            hc_mask,
            p_swing_all,
        ),
    ]:
        if int(msk.sum()) > 0:
            bm = compute_classification_metrics(y_5d_all[msk], p_arr[msk])
            breakout_rows.append(
                {
                    "model": mod_n,
                    "subset": sub_lbl,
                    "coverage_pct": round(float(msk.mean() * 100.0), 2),
                    **bm,
                }
            )
    breakout_df = pd.DataFrame(breakout_rows)
    breakout_df.to_csv(BN_RESULTS_DIR / "breakout_metrics.csv", index=False)

    # Save Regime Metrics (`multimodal_regime_metrics.csv`)
    reg_rows = []
    reg_models = [
        "option_edge_late_fusion_v4",
        "option_edge_master_signal_v4",
        "hybrid_fusion_v2",
        "option_edge_v3_net",
        "hybrid_fusion_v3",
        "visual_hog_vit_v3",
        "vit_only",
        "price_only_v3",
        "options_only_v3",
        "macro_only_v3",
    ]
    for m_name in reg_models:
        col = f"prob_{m_name}"
        for stype in ["regime_vol", "regime_trend"]:
            for sval, grp in oof.groupby(stype):
                rm = compute_classification_metrics(grp["target_1d"], grp[col])
                reg_rows.append({"model": m_name, "slice_type": stype, "slice_value": str(sval), **rm})
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(BN_RESULTS_DIR / "multimodal_regime_metrics.csv", index=False)

    print(f"\n=== BANKNIFTY Modeling Complete in {time.perf_counter() - t0:.1f}s ===")
    print("\n--- Task A: Modality Ablation (700 OOF Days) ---")
    print(mod_df[["model", "accuracy", "f1", "mcc", "roc_auc", "brier_score", "ece"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n--- Task B: Weekly Trend Regime (700 OOF Days) ---")
    print(trend_df[["model", "accuracy", "f1", "mcc", "roc_auc", "reversal_days", "reversal_accuracy", "reversal_trigger_f1"]].to_string(index=False))
    print("\n--- Task C: 5-Day Breakouts (purge=5) ---")
    print(breakout_df[["model", "subset", "n_samples", "accuracy", "f1", "mcc", "roc_auc"]].to_string(index=False))
    return {"oof": oof, "mod_df": mod_df, "trend_df": trend_df, "breakout_df": breakout_df}


if __name__ == "__main__":
    run_banknifty_pipeline()
