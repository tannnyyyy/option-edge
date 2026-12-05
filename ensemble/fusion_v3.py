"""OptionEdge v3 4-Modality Multi-Task Fusion Engine (ViT + HOG + Options + Macro/Price).

Combines 4 strictly zero-leakage modalities across the exact 5 purged walk-forward folds
(700 OOF test days: 2024-01-16 to 2026-11-25):
    - Modality 1: Frozen ViT (`vit_tiny_patch16_224`) embeddings -> fold-fit PCA(12)
    - Modality 2: HOG candlestick geometry descriptors (Kpereobong 2025) -> fold-fit PCA(8)
    - Modality 3: Black-76 Options Microstructure (9 domain features)
    - Modality 4: Price Technicals + Global Macro / BankNifty Lead-Lag (16 features)

Executes 3 tasks + 4-modality ablation strictly out-of-sample:
    - TASK A: Next-Day Direction (`target_1d`, purge=1) -> `hybrid_fusion_v3` & `option_edge_v3_net`
      + 4-Modality Ablation (`results/modality_ablation_v3.csv` & `results/ablation_metrics.csv`)
    - TASK B: Short-Term Weekly Options Trend Regime (`target_trend_next`, purge=1)
      -> `trend_fusion_v3` vs `persistence_baseline` & `majority_baseline`, including
      Turning-Point / Reversal Detection F1 (`results/trend_regime_metrics.csv`)
    - TASK C: 5-Day Significant Move / Breakout (`target_5d` + `is_big_move_5d`, purge=5)
      -> `swing_fusion_v3` (`results/breakout_metrics.csv`)

Saves Fold-5 `OptionEdgeV3Net` checkpoint (`models/checkpoints/multimodal_fusion_final.pt`)
and 20-feature scaler (`models/checkpoints/fusion_scaler_v3.joblib`) for ONNX v3 export.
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
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ensemble.fusion_v2 import (  # noqa: E402
    DECISIVE_RET_1D,
    DECISIVE_RET_5D,
    _logit,
    _sigmoid,
    fit_monotonic_platt,
)
from features.hog_vit import (  # noqa: E402
    HOG_OUT_PATH,
    VIT_OUT_PATH,
    fit_transform_visual_pca,
)
from models.multimodal_architectures import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    OptionEdgeV3Net,
)
from models.walk_forward import (  # noqa: E402
    WalkForwardFold,
    compute_classification_metrics,
    generate_purged_walk_forward_splits,
    load_walk_forward_splits,
)

DATASET_PATH = PROJECT_ROOT / "features" / "dataset.parquet"
SPLITS_PATH = PROJECT_ROOT / "results" / "walk_forward_splits.json"
OOF_PATH = PROJECT_ROOT / "results" / "multimodal_oof_predictions.parquet"
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

SEED = 42

OPTIONS_V3_COLS = [
    "gamma_oi_imbalance",
    "atm_gamma",
    "pcr_oi",
    "iv_skew",
    "iv_rv_spread",
    "atm_delta_ce",
    "pcr_oi_z20",
    "atm_iv_chg_1d",
    "oi_net_change_ratio",
]

PRICE_V3_COLS = [
    "gap_open",
    "intraday_range",
    "candle_body",
    "sma_20_ratio",
    "ret_1d",
    "rsi_14",
]

MACRO_V3_COLS = [
    "bn_ret_1d",
    "bn_ret_5d",
    "bn_nifty_rs_5d",
    "bn_nifty_ratio_z20",
    "sp500_ret_1d_lag1",
    "sp500_ret_5d_lag1",
    "nasdaq_ret_1d_lag1",
    "us_vix_lag1",
    "us_vix_chg_1d_lag1",
    "india_us_vix_spread",
    "usdinr_ret_1d_lag1",
    "usdinr_ret_5d_lag1",
    "brent_ret_5d_lag1",
    "us10y_chg_5d_lag1",
]

# Compact 20-feature tabular vector for ONNX-exportable OptionEdgeV3Net
TOP20_V3_FEATURES = OPTIONS_V3_COLS + PRICE_V3_COLS + [
    "bn_nifty_rs_5d",
    "bn_ret_1d",
    "sp500_ret_1d_lag1",
    "india_us_vix_spread",
    "usdinr_ret_1d_lag1",
]
assert len(TOP20_V3_FEATURES) == 20


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def fit_v3_ensemble_fold(
    X_all: np.ndarray,
    y: np.ndarray,
    fold: WalkForwardFold,
    *,
    decisive_fwd_ret: np.ndarray | None = None,
    decisive_thresh: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Train diverse strongly-regularized 4-model ensemble on fit_idx, Platt-calibrate on val_idx."""
    scaler = StandardScaler()
    scaler.fit(X_all[fold.fit_idx])
    X_scaled = scaler.transform(X_all)

    if decisive_fwd_ret is not None and decisive_thresh > 0.0:
        mask = np.abs(decisive_fwd_ret[fold.fit_idx]) >= decisive_thresh
        fit_use = fold.fit_idx[mask]
        if len(fit_use) < 100 or len(np.unique(y[fit_use])) < 2:
            fit_use = fold.fit_idx
    else:
        fit_use = fold.fit_idx

    X_fit, y_fit = X_scaled[fit_use], y[fit_use]
    X_val, y_val = X_scaled[fold.val_idx], y[fold.val_idx]
    X_test = X_scaled[fold.test_idx]

    recency_w = np.linspace(0.6, 1.4, len(fit_use), dtype=np.float64)
    recency_w = recency_w / recency_w.mean()
    pos_ratio = float((y_fit == 0).sum() / max((y_fit == 1).sum(), 1))
    sample_w = np.where(y_fit == 1, recency_w * pos_ratio, recency_w)

    # 1. HistGradientBoostingClassifier
    hgb = HistGradientBoostingClassifier(
        max_depth=3,
        max_iter=150,
        learning_rate=0.03,
        min_samples_leaf=20,
        l2_regularization=5.0,
        early_stopping=False,
        random_state=SEED,
    )
    hgb.fit(X_fit, y_fit, sample_weight=sample_w)
    p_hgb_val = hgb.predict_proba(X_val)[:, 1]
    p_hgb_test = hgb.predict_proba(X_test)[:, 1]

    # 2. XGBClassifier (early-stopped strictly on val_idx)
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

    # 3. ExtraTreesClassifier
    et = ExtraTreesClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=15,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    et.fit(X_fit, y_fit)
    p_et_val = et.predict_proba(X_val)[:, 1]
    p_et_test = et.predict_proba(X_test)[:, 1]

    # 4. Strongly regularized LogisticRegression
    lr = LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=SEED)
    lr.fit(X_fit, y_fit)
    p_lr_val = lr.predict_proba(X_val)[:, 1]
    p_lr_test = lr.predict_proba(X_test)[:, 1]

    # Logit-space equal blend -> strictly val_idx-only monotonic Platt calibration
    blend_val_raw = _logit(0.25 * (p_hgb_val + p_xgb_val + p_et_val + p_lr_val))
    blend_test_raw = _logit(0.25 * (p_hgb_test + p_xgb_test + p_et_test + p_lr_test))

    scale, bias = fit_monotonic_platt(blend_val_raw, y_val)
    p_val_cal = _sigmoid(scale * blend_val_raw + bias)
    p_test_cal = _sigmoid(scale * blend_test_raw + bias)
    return p_val_cal, p_test_cal


def train_option_edge_v3_net_fold(
    vit_embs: np.ndarray,
    X_top20: np.ndarray,
    y: np.ndarray,
    fwd_ret: np.ndarray,
    fold: WalkForwardFold,
    device: torch.device,
    *,
    max_epochs: int = 50,
    patience: int = 12,
    batch_size: int = 32,
    label_smoothing: float = 0.05,
    seed: int = SEED,
) -> tuple[OptionEdgeV3Net, StandardScaler, np.ndarray, np.ndarray]:
    """Train ONNX-exportable OptionEdgeV3Net (frozen ViT + Top-20 Options/Macro/Price + Platt)."""
    set_seed(seed)

    scaler = StandardScaler()
    scaler.fit(X_top20[fold.fit_idx])
    X_scaled = scaler.transform(X_top20).astype(np.float32)

    dec_mask = np.abs(fwd_ret[fold.fit_idx]) >= DECISIVE_RET_1D
    fit_dec = fold.fit_idx[dec_mask]

    y_fit = y[fit_dec].astype(np.float32)
    n_pos = float((y_fit == 1.0).sum())
    n_neg = float((y_fit == 0.0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32, device=device)
    y_fit_smooth = y_fit * (1.0 - label_smoothing) + 0.5 * label_smoothing

    fit_ds = TensorDataset(
        torch.from_numpy(vit_embs[fit_dec]),
        torch.from_numpy(X_scaled[fit_dec]),
        torch.from_numpy(y_fit_smooth),
    )
    g = torch.Generator()
    g.manual_seed(seed)
    fit_loader = DataLoader(fit_ds, batch_size=batch_size, shuffle=True, generator=g)

    emb_val_t = torch.from_numpy(vit_embs[fold.val_idx]).to(device)
    tab_val_t = torch.from_numpy(X_scaled[fold.val_idx]).to(device)
    y_val_np = y[fold.val_idx].astype(np.int64)

    emb_test_t = torch.from_numpy(vit_embs[fold.test_idx]).to(device)
    tab_test_t = torch.from_numpy(X_scaled[fold.test_idx]).to(device)

    model = OptionEdgeV3Net(tabular_dim=X_top20.shape[1], pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.trainable_params(), lr=1e-3, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for _epoch in range(max_epochs):
        model.train()
        for eb, tb, yb in fit_loader:
            eb, tb, yb = eb.to(device), tb.to(device), yb.to(device).unsqueeze(1)
            optimizer.zero_grad(set_to_none=True)
            logits = model.forward_from_embeddings(eb, tb, apply_calibration=False)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_params(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = (
                model.forward_from_embeddings(emb_val_t, tab_val_t, apply_calibration=False)
                .squeeze(1)
                .cpu()
                .numpy()
            )
        val_auc = float(roc_auc_score(y_val_np, val_logits)) if len(np.unique(y_val_np)) == 2 else 0.5
        if val_auc > best_score + 1e-4:
            best_score = val_auc
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        raw_val = (
            model.forward_from_embeddings(emb_val_t, tab_val_t, apply_calibration=False)
            .squeeze(1)
            .cpu()
            .numpy()
        )
        raw_test = (
            model.forward_from_embeddings(emb_test_t, tab_test_t, apply_calibration=False)
            .squeeze(1)
            .cpu()
            .numpy()
        )

    scale, bias = fit_monotonic_platt(raw_val, y_val_np)
    model.set_platt_calibration(scale, bias)
    return model, scaler, _sigmoid(scale * raw_val + bias), _sigmoid(scale * raw_test + bias)


def run_fusion_v3() -> dict[str, Any]:
    """Execute OptionEdge v3 across Tasks A (1d), B (Trend Regime), C (5d Breakout) + 4-Modality Ablation."""
    t0 = time.perf_counter()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== OptionEdge v3 4-Modality Multi-Task Fusion (device={device} | {device_name}) ===")

    df = pd.read_parquet(DATASET_PATH).sort_values("date", ascending=True).reset_index(drop=True)
    folds_1d = load_walk_forward_splits(SPLITS_PATH)
    oof = pd.read_parquet(OOF_PATH)

    vit_embs = np.load(VIT_OUT_PATH).astype(np.float32)
    hog_feats = np.load(HOG_OUT_PATH).astype(np.float32)
    assert len(vit_embs) == len(hog_feats) == len(df) == 1190

    X_price = df[PRICE_V3_COLS].to_numpy(dtype=np.float64)
    X_opts = df[OPTIONS_V3_COLS].to_numpy(dtype=np.float64)
    X_macro = df[MACRO_V3_COLS].to_numpy(dtype=np.float64)
    X_top20 = df[TOP20_V3_FEATURES].to_numpy(dtype=np.float64)
    X_trend_ctx = df[["ema_5_15_spread", "prev_trend_state"]].to_numpy(dtype=np.float64)

    y_1d = df["target_1d"].to_numpy(dtype=np.int64)
    fwd_1d = df["fwd_ret_1d"].to_numpy(dtype=np.float64)
    y_trend = df["target_trend_next"].to_numpy(dtype=np.int64)
    prev_trend = df["prev_trend_state"].to_numpy(dtype=np.int64)

    # =================== TASK A: 1-Day Direction + 4-Modality Ablation ===================
    print("\n--- TASK A: Next-Day Direction (target_1d, purge=1) + 4-Modality Ablation ---")
    mod_oof: dict[str, list[np.ndarray]] = {
        "price_only_v3": [],
        "options_only_v3": [],
        "macro_only_v3": [],
        "visual_hog_vit_v3": [],
        "option_edge_v3_net": [],
        "full_4mod_ensemble_v3": [],
        "hybrid_fusion_v3": [],
    }

    # =================== TASK B: Weekly Options Trend Regime ===================
    trend_oof_v3: list[np.ndarray] = []
    trend_oof_maj: list[np.ndarray] = []
    trend_oof_pers: list[np.ndarray] = []
    trend_y_all: list[np.ndarray] = []
    trend_prev_all: list[np.ndarray] = []

    final_v3_model: OptionEdgeV3Net | None = None
    final_v3_scaler: StandardScaler | None = None

    for fold in folds_1d:
        # Fold-isolated PCA(12) on ViT + PCA(8) on HOG strictly on fit_idx
        vit_p12, hog_p8 = fit_transform_visual_pca(
            vit_embs, hog_feats, fold.fit_idx, vit_dim=12, hog_dim=8, seed=SEED
        )
        X_vis = np.hstack([vit_p12, hog_p8])
        X_full_4mod = np.hstack([X_opts, X_price, X_macro, X_vis])

        # Single-modality ablations on exact same 4-model ensemble
        _, p_price = fit_v3_ensemble_fold(X_price, y_1d, fold, decisive_fwd_ret=fwd_1d, decisive_thresh=DECISIVE_RET_1D)
        _, p_opts = fit_v3_ensemble_fold(X_opts, y_1d, fold, decisive_fwd_ret=fwd_1d, decisive_thresh=DECISIVE_RET_1D)
        _, p_macro = fit_v3_ensemble_fold(X_macro, y_1d, fold, decisive_fwd_ret=fwd_1d, decisive_thresh=DECISIVE_RET_1D)
        _, p_vis = fit_v3_ensemble_fold(X_vis, y_1d, fold, decisive_fwd_ret=fwd_1d, decisive_thresh=DECISIVE_RET_1D)

        # Full 4-modality ensemble
        p_4mod_val, p_4mod_test = fit_v3_ensemble_fold(
            X_full_4mod, y_1d, fold, decisive_fwd_ret=fwd_1d, decisive_thresh=DECISIVE_RET_1D
        )

        # ONNX-exportable OptionEdgeV3Net (Frozen ViT + Top-20 Options/Macro/Price + Platt)
        v3_net, v3_scaler, p_net_val, p_net_test = train_option_edge_v3_net_fold(
            vit_embs, X_top20, y_1d, fwd_1d, fold, device, seed=SEED + fold.fold
        )

        # Hybrid Fusion v3: calibrated blend of Full 4-Modality Ensemble (70%) + OptionEdgeV3Net (30%)
        raw_hyb_val = _logit(0.70 * p_4mod_val + 0.30 * p_net_val)
        raw_hyb_test = _logit(0.70 * p_4mod_test + 0.30 * p_net_test)
        a_h, b_h = fit_monotonic_platt(raw_hyb_val, y_1d[fold.val_idx])
        p_hyb_test = _sigmoid(a_h * raw_hyb_test + b_h)

        mod_oof["price_only_v3"].append(p_price)
        mod_oof["options_only_v3"].append(p_opts)
        mod_oof["macro_only_v3"].append(p_macro)
        mod_oof["visual_hog_vit_v3"].append(p_vis)
        mod_oof["option_edge_v3_net"].append(p_net_test)
        mod_oof["full_4mod_ensemble_v3"].append(p_4mod_test)
        mod_oof["hybrid_fusion_v3"].append(p_hyb_test)

        # TASK B: Weekly Options Trend Regime (all 4 modalities + backward EMA5/15 spread & state)
        X_trend_full = np.hstack([X_trend_ctx, X_opts, X_price, X_macro, X_vis])
        _, p_tr_test = fit_v3_ensemble_fold(X_trend_full, y_trend, fold, decisive_fwd_ret=None, decisive_thresh=0.0)
        trend_oof_v3.append(p_tr_test)
        trend_oof_maj.append(np.full(len(fold.test_idx), float(y_trend[fold.train_idx].mean())))
        trend_oof_pers.append(prev_trend[fold.test_idx].astype(np.float64))
        trend_y_all.append(y_trend[fold.test_idx])
        trend_prev_all.append(prev_trend[fold.test_idx])

        m_hyb = compute_classification_metrics(y_1d[fold.test_idx], p_hyb_test)
        m_net = compute_classification_metrics(y_1d[fold.test_idx], p_net_test)
        m_tr = compute_classification_metrics(y_trend[fold.test_idx], p_tr_test)
        print(
            f"  Fold {fold.fold}/5 | 1d HybridV3 Acc={m_hyb['accuracy']:.4f} AUC={m_hyb['roc_auc']:.4f} | "
            f"V3Net Acc={m_net['accuracy']:.4f} F1={m_net['f1']:.4f} AUC={m_net['roc_auc']:.4f} | "
            f"TrendV3 Acc={m_tr['accuracy']:.4f} AUC={m_tr['roc_auc']:.4f}"
        )

        if fold.fold == len(folds_1d):
            final_v3_model = v3_net
            final_v3_scaler = v3_scaler

    # Save Fold-5 OptionEdgeV3Net checkpoint + 20-feature scaler for ONNX v3 export
    assert final_v3_model is not None and final_v3_scaler is not None
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    v3_ckpt_path = CHECKPOINT_DIR / "multimodal_fusion_final.pt"
    v3_scaler_path = CHECKPOINT_DIR / "fusion_scaler_v3.joblib"

    torch.save(
        {
            "arch": "OptionEdgeV3Net",
            "state_dict": {k: v.detach().cpu() for k, v in final_v3_model.state_dict().items()},
            "model_kwargs": {"tabular_dim": len(TOP20_V3_FEATURES), "pretrained": False},
            "feature_cols": TOP20_V3_FEATURES,
            "chart_dir": "charts/w30_plain",
            "backbone": "vit_tiny_patch16_224",
            "imagenet_mean": IMAGENET_MEAN,
            "imagenet_std": IMAGENET_STD,
        },
        v3_ckpt_path,
    )
    joblib.dump(final_v3_scaler, v3_scaler_path)
    print(f"\nSaved Fold-5 OptionEdgeV3Net checkpoint: {v3_ckpt_path}")
    print(f"Saved Fold-5 v3 scaler (20 features)   : {v3_scaler_path}")

    # Update multimodal_oof_predictions.parquet with v3 columns
    oof["prob_option_edge_v3_net"] = np.concatenate(mod_oof["option_edge_v3_net"])
    oof["prob_hybrid_fusion_v3"] = np.concatenate(mod_oof["hybrid_fusion_v3"])
    oof["prob_trend_v3"] = np.concatenate(trend_oof_v3)
    oof["target_trend_next"] = np.concatenate(trend_y_all)
    oof["prev_trend_state"] = np.concatenate(trend_prev_all)
    assert int(oof.isna().sum().sum()) == 0
    oof.to_parquet(OOF_PATH, index=False)

    # Save 4-Modality Ablation CSV (results/modality_ablation_v3.csv)
    mod_ab_specs = [
        ("price_only_v3", "Price Technicals Only (6 features)"),
        ("options_only_v3", "Black-76 Options Microstructure Only (9 features)"),
        ("macro_only_v3", "Global Macro + BankNifty Lead-Lag Only (14 features)"),
        ("visual_hog_vit_v3", "Visual Only: ViT (PCA-12) + HOG (PCA-8)"),
        ("option_edge_v3_net", "ONNX Neural Net: Frozen ViT + Top-20 Options/Macro/Price"),
        ("hybrid_fusion_v3", "Full 4-Modality Fusion (ViT + HOG + Options + Macro/Price)"),
    ]
    mod_ab_rows: list[dict[str, Any]] = []
    for key, desc in mod_ab_specs:
        p_all = np.concatenate(mod_oof[key])
        pooled = compute_classification_metrics(oof["target_1d"], p_all)
        fold_accs = [
            compute_classification_metrics(
                oof.loc[oof["fold"] == k, "target_1d"], p_all[oof["fold"].values == k]
            )["accuracy"]
            for k in range(1, 6)
        ]
        mod_ab_rows.append(
            {
                "model": key,
                "modality_description": desc,
                **pooled,
                "accuracy_fold_mean": float(np.mean(fold_accs)),
                "accuracy_fold_std": float(np.std(fold_accs, ddof=1)),
            }
        )
    mod_ab_df = pd.DataFrame(mod_ab_rows)
    mod_ab_df.to_csv(RESULTS_DIR / "modality_ablation_v3.csv", index=False)

    # Update master results/ablation_metrics.csv cleanly (v1 + v2 + v3)
    master_specs = [
        ("majority_baseline", "baseline"),
        ("prev_direction_baseline", "baseline"),
        ("logistic_regression", "tabular_only"),
        ("random_forest", "tabular_only"),
        ("xgboost", "tabular_only"),
        ("lstm", "tabular_only"),
        ("tabular_transformer", "tabular_only"),
        ("tabular_ensemble", "tabular_only"),
        ("vit_only", "visual_only"),
        ("late_fusion_net", "multimodal_v1"),
        ("hybrid_stacking", "multimodal_v1"),
        ("hybrid_blend", "multimodal_v1"),
        ("option_edge_v2_net", "multimodal_v2"),
        ("multimodal_logreg_v2", "multimodal_v2"),
        ("multimodal_xgb_v2", "multimodal_v2"),
        ("hybrid_fusion_v2", "multimodal_v2"),
        ("option_edge_v3_net", "multimodal_v3"),
        ("hybrid_fusion_v3", "multimodal_v3"),
    ]
    ab_rows: list[dict[str, Any]] = []
    for m_name, mod_tag in master_specs:
        col = f"prob_{m_name}"
        pooled = compute_classification_metrics(oof["target_1d"], oof[col])
        fold_ms = [
            compute_classification_metrics(g["target_1d"], g[col])
            for _, g in oof.groupby("fold", sort=True)
        ]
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
    ab_df.to_csv(RESULTS_DIR / "ablation_metrics.csv", index=False)

    # =================== TASK B METRICS: Weekly Options Trend Regime ===================
    yt_all = np.concatenate(trend_y_all)
    pt_prev = np.concatenate(trend_prev_all)
    rev_mask = yt_all != pt_prev
    rev_n = int(rev_mask.sum())

    trend_rows: list[dict[str, Any]] = []
    for name, probs in [
        ("majority_baseline", np.concatenate(trend_oof_maj)),
        ("persistence_baseline", np.concatenate(trend_oof_pers)),
        ("trend_fusion_v3", np.concatenate(trend_oof_v3)),
    ]:
        m = compute_classification_metrics(yt_all, probs)
        preds = (probs >= 0.5).astype(np.int64)
        # Reversal / Turning-Point Detection: did the model correctly anticipate the regime flip?
        rev_acc = float((preds[rev_mask] == yt_all[rev_mask]).mean()) if rev_n > 0 else 0.0
        rev_f1_macro = (
            float(f1_score(yt_all[rev_mask], preds[rev_mask], average="macro", zero_division=0))
            if rev_n > 0
            else 0.0
        )
        # Also binary reversal-trigger F1: predicting "a reversal will happen tomorrow" (pred != prev_trend)
        actual_flip = rev_mask.astype(np.int64)
        pred_flip = (preds != pt_prev).astype(np.int64)
        flip_f1 = float(f1_score(actual_flip, pred_flip, zero_division=0))
        trend_rows.append(
            {
                "model": name,
                **m,
                "reversal_days": rev_n,
                "reversal_accuracy": round(rev_acc, 4),
                "reversal_macro_f1": round(rev_f1_macro, 4),
                "reversal_trigger_f1": round(flip_f1, 4),
            }
        )
    trend_df = pd.DataFrame(trend_rows)
    trend_df.to_csv(RESULTS_DIR / "trend_regime_metrics.csv", index=False)

    # =================== TASK C: 5-Day Significant Move / Breakout ===================
    print("\n--- TASK C: 5-Day Significant Move / Breakout (target_5d, purge=5) ---")
    y_5d = df["target_5d"].to_numpy(dtype=np.int64)
    fwd_5d = df["fwd_ret_5d"].to_numpy(dtype=np.float64)
    big_5d = df["is_big_move_5d"].to_numpy(dtype=bool)

    folds_5d = generate_purged_walk_forward_splits(
        df["date"], n_splits=5, min_train_size=480, test_size=140, purge_gap=5, val_frac=0.15
    )

    sw_probs_list: list[np.ndarray] = []
    sw_y_list: list[np.ndarray] = []
    sw_big_list: list[np.ndarray] = []
    sw_maj_list: list[np.ndarray] = []

    for fold in folds_5d:
        vit_p12, hog_p8 = fit_transform_visual_pca(
            vit_embs, hog_feats, fold.fit_idx, vit_dim=12, hog_dim=8, seed=SEED
        )
        X_full_5d = np.hstack([X_opts, X_price, X_macro, vit_p12, hog_p8])
        _, p_sw = fit_v3_ensemble_fold(
            X_full_5d, y_5d, fold, decisive_fwd_ret=fwd_5d, decisive_thresh=DECISIVE_RET_5D
        )
        sw_probs_list.append(p_sw)
        sw_y_list.append(y_5d[fold.test_idx])
        sw_big_list.append(big_5d[fold.test_idx])
        sw_maj_list.append(np.full(len(fold.test_idx), float(y_5d[fold.train_idx].mean())))

    sw_p_all = np.concatenate(sw_probs_list)
    sw_y_all = np.concatenate(sw_y_list)
    sw_big_all = np.concatenate(sw_big_list)
    sw_maj_all = np.concatenate(sw_maj_list)

    breakout_rows = [
        {
            "model": "majority_baseline_5d",
            "subset": "All OOF days (100%)",
            "coverage_pct": 100.0,
            **compute_classification_metrics(sw_y_all, sw_maj_all),
        },
        {
            "model": "swing_fusion_v3",
            "subset": "All OOF days (100%)",
            "coverage_pct": 100.0,
            **compute_classification_metrics(sw_y_all, sw_p_all),
        },
        {
            "model": "swing_fusion_v3",
            "subset": "Significant Swings (|fwd_ret_5d| >= 1.0%)",
            "coverage_pct": round(float(sw_big_all.mean() * 100.0), 2),
            **compute_classification_metrics(sw_y_all[sw_big_all], sw_p_all[sw_big_all]),
        },
        {
            "model": "swing_fusion_v3",
            "subset": "High-Conviction Significant Swings (|p-0.5|>=0.05 & |ret_5d|>=1%)",
            "coverage_pct": round(
                float(((np.abs(sw_p_all - 0.5) >= 0.05) & sw_big_all).mean() * 100.0), 2
            ),
            **compute_classification_metrics(
                sw_y_all[(np.abs(sw_p_all - 0.5) >= 0.05) & sw_big_all],
                sw_p_all[(np.abs(sw_p_all - 0.5) >= 0.05) & sw_big_all],
            ),
        },
    ]
    breakout_df = pd.DataFrame(breakout_rows)
    breakout_df.to_csv(RESULTS_DIR / "breakout_metrics.csv", index=False)

    # Also update conviction_accuracy.csv with both hybrid_fusion_v2 and hybrid_fusion_v3
    conv_rows: list[dict[str, Any]] = []
    for m_col, m_label in [("prob_hybrid_fusion_v3", "hybrid_fusion_v3"), ("prob_hybrid_fusion_v2", "hybrid_fusion_v2")]:
        p = oof[m_col].to_numpy(dtype=np.float64)
        yt = oof["target_1d"].to_numpy(dtype=np.int64)
        conf = np.abs(p - 0.5)
        q75 = float(np.quantile(conf, 0.75))
        for t_name, mask in [
            ("All days (100% coverage)", np.ones(len(p), dtype=bool)),
            ("Active trades (p >= 0.52 or p <= 0.48)", (p >= 0.52) | (p <= 0.48)),
            ("High-conviction (p >= 0.55 or p <= 0.45)", (p >= 0.55) | (p <= 0.45)),
            ("Top-quartile confidence (top 25% |p - 0.5|)", conf >= q75),
        ]:
            m = compute_classification_metrics(yt[mask], p[mask]) if mask.sum() > 0 else {"n_samples": 0}
            conv_rows.append(
                {"model": m_label, "tier": t_name, "coverage_pct": round(float(mask.mean() * 100.0), 2), **m}
            )
    pd.DataFrame(conv_rows).to_csv(RESULTS_DIR / "conviction_accuracy.csv", index=False)

    # Print full v3 summary tables
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 240)
    print(f"\n=== OptionEdge v3 Multi-Task Fusion Complete in {time.perf_counter() - t0:.2f}s ===")

    print("\n--- 1. 4-Modality Ablation (results/modality_ablation_v3.csv, target_1d, n=700 OOF) ---")
    print(
        mod_ab_df[
            ["model", "accuracy", "f1", "mcc", "roc_auc", "brier_score", "ece", "accuracy_fold_std"]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    print("\n--- 2. Weekly Options Trend Regime (results/trend_regime_metrics.csv, target_trend_next, n=700 OOF) ---")
    print(
        trend_df[
            [
                "model",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "mcc",
                "roc_auc",
                "reversal_days",
                "reversal_accuracy",
                "reversal_macro_f1",
                "reversal_trigger_f1",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    print("\n--- 3. 5-Day Significant Breakout (results/breakout_metrics.csv, purge=5) ---")
    print(
        breakout_df[
            ["model", "subset", "n_samples", "coverage_pct", "accuracy", "f1", "mcc", "roc_auc", "brier_score"]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    return {
        "mod_ab_df": mod_ab_df,
        "trend_df": trend_df,
        "breakout_df": breakout_df,
    }


if __name__ == "__main__":
    run_fusion_v3()
