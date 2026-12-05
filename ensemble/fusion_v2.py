"""OptionEdge v2 Leak-Free Multi-Modal Fusion, Calibration, 5d Swing & Conviction Analysis.

Upgrades over v1:
    1. Switches primary chart input to `charts/w30_plain/` (strongest Phase 4 visual variant).
    2. Freezes all 12 ViT blocks (`OptionEdgeV2Net`) + compacts tabular input to top-15 domain
       options/technical features to prevent Fold-1 overfitting.
    3. Denoises `fit_idx` ONLY by training on decisive days (`|fwd_ret_1d| >= 0.0020`), while
       validating on ALL `val_idx` and testing on ALL 700 unseen `test_idx` days.
    4. Applies strictly monotonic Platt calibration fit ONLY on `val_idx` so Fold-5 F1 > 0
       and probabilities are well-centered.
    5. Extracts 192-dim frozen ViT embeddings once, fits fold-local PCA(10) strictly on `fit_idx`,
       and trains `multimodal_logreg_v2`, `multimodal_xgb_v2`, and `hybrid_fusion_v2`.
    6. Evaluates 5-day swing horizon (`target_5d`, purge_gap=5) -> `results/swing_5d_multimodal.csv`.
    7. Computes Conviction-Filtered Accuracy -> `results/conviction_accuracy.csv`.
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
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.multimodal_architectures import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    OptionEdgeV2Net,
    _create_vit_backbone,
)
from models.vit_branch import preload_chart_images  # noqa: E402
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
PLAIN_CHART_DIR = PROJECT_ROOT / "charts" / "w30_plain"
EMBED_CACHE_PATH = CHECKPOINT_DIR / "vit_w30_plain_embeddings.npy"

SEED = 42
DECISIVE_RET_1D = 0.0020  # ±0.20% flat-day noise filter (fit_idx ONLY)
DECISIVE_RET_5D = 0.0050  # ±0.50% swing-day noise filter (fit_idx ONLY)
PCA_COMPONENTS = 10

TOP15_FEATURES = [
    "gap_open",
    "gamma_oi_imbalance",
    "atm_gamma",
    "pcr_oi",
    "iv_skew",
    "iv_rv_spread",
    "atm_delta_ce",
    "intraday_range",
    "candle_body",
    "sma_20_ratio",
    "ret_1d",
    "ret_5d",
    "rsi_14",
    "vix_sma10_ratio",
    "pcr_oi_z20",
]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def fit_monotonic_platt(val_logits: np.ndarray, y_val: np.ndarray) -> tuple[float, float]:
    """Fit strictly monotonic Platt calibration (scale > 0, bias) on val_idx ONLY.

    Guarantees well-centered probabilities around the validation base rate without
    ever inverting ranking (ROC-AUC preserved) or collapsing Fold-5 F1 to 0.
    """
    z = np.asarray(val_logits, dtype=np.float64).reshape(-1)
    y = np.asarray(y_val, dtype=np.float64).reshape(-1)

    # First check standard LogisticRegression; if positive slope, use it as warm start
    lr = LogisticRegression(C=1.0, max_iter=500)
    lr.fit(z.reshape(-1, 1), y.astype(np.int64))
    init_scale = float(np.clip(lr.coef_[0, 0], 0.5, 4.0))
    init_bias = float(np.clip(lr.intercept_[0], -2.0, 2.0))

    def _nll(params: np.ndarray) -> float:
        a, b = params[0], params[1]
        p = _sigmoid(a * z + b)
        p = np.clip(p, 1e-7, 1.0 - 1e-7)
        # Small L2 anchor on scale toward 1.0 to avoid extreme overconfidence on small val tails
        reg = 0.02 * (a - 1.0) ** 2
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)) + reg)

    res = minimize(
        _nll,
        x0=np.array([init_scale, init_bias], dtype=np.float64),
        bounds=[(0.35, 4.0), (-2.5, 2.5)],
        method="L-BFGS-B",
    )
    scale, bias = float(res.x[0]), float(res.x[1])

    # Ensure calibrated val probabilities actually span across 0.50 (avoid single-class collapse)
    cal_probs = _sigmoid(scale * z + bias)
    if (cal_probs >= 0.5).all() or (cal_probs < 0.5).all():
        # Center median logit at 0.0 (equivalent to p=0.50 decision boundary)
        bias = float(-scale * np.median(z))
    return scale, bias


def extract_frozen_vit_embeddings(
    dates: pd.Series,
    chart_dir: Path = PLAIN_CHART_DIR,
    cache_path: Path = EMBED_CACHE_PATH,
    device: torch.device | None = None,
) -> np.ndarray:
    """Extract 192-dim frozen vit_tiny_patch16_224 embeddings for all dates once."""
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape == (len(dates), 192):
            print(f"Loaded cached frozen ViT embeddings: {cache_path} {arr.shape}")
            return arr.astype(np.float32)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()
    images_uint8 = preload_chart_images(dates, chart_dir)
    backbone = _create_vit_backbone(pretrained=True, unfreeze_last_n=0).to(device)
    backbone.eval()

    mean_t = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    embs: list[np.ndarray] = []
    batch_size = 32
    with torch.no_grad():
        for start in range(0, len(images_uint8), batch_size):
            xb = images_uint8[start : start + batch_size].to(device).float().div_(255.0)
            xb = (xb - mean_t) / std_t
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                e = backbone(xb)
            embs.append(e.float().cpu().numpy())

    out = np.concatenate(embs, axis=0).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, out)
    print(f"Extracted & cached frozen ViT embeddings {out.shape} in {time.perf_counter() - t0:.2f}s")
    del backbone
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def train_option_edge_v2_fold(
    vit_embs: np.ndarray,
    X_top15: np.ndarray,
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
) -> tuple[OptionEdgeV2Net, StandardScaler, np.ndarray, np.ndarray]:
    """Train OptionEdgeV2Net on decisive fit_idx rows, early stop on val_idx ROC-AUC, Platt-calibrate."""
    set_seed(seed)

    # 1. Fit 15-feature scaler strictly on full fit_idx
    scaler = StandardScaler()
    scaler.fit(X_top15[fold.fit_idx])
    X_scaled = scaler.transform(X_top15).astype(np.float32)

    # 2. Denoise training targets STRICTLY inside fit_idx (drop flat ±0.20% noise days)
    decisive_mask = np.abs(fwd_ret[fold.fit_idx]) >= DECISIVE_RET_1D
    fit_dec_idx = fold.fit_idx[decisive_mask]

    y_fit = y[fit_dec_idx].astype(np.float32)
    n_pos = float((y_fit == 1.0).sum())
    n_neg = float((y_fit == 0.0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32, device=device)

    # Label smoothing applied strictly to decisive training labels
    y_fit_smooth = y_fit * (1.0 - label_smoothing) + 0.5 * label_smoothing

    fit_ds = TensorDataset(
        torch.from_numpy(vit_embs[fit_dec_idx]),
        torch.from_numpy(X_scaled[fit_dec_idx]),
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

    model = OptionEdgeV2Net(tabular_dim=X_top15.shape[1], pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.trainable_params(), lr=1e-3, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for _epoch in range(max_epochs):
        model.train()
        for eb, tb, yb in fit_loader:
            eb = eb.to(device)
            tb = tb.to(device)
            yb = yb.to(device).unsqueeze(1)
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
        raw_val_logits = (
            model.forward_from_embeddings(emb_val_t, tab_val_t, apply_calibration=False)
            .squeeze(1)
            .cpu()
            .numpy()
        )
        raw_test_logits = (
            model.forward_from_embeddings(emb_test_t, tab_test_t, apply_calibration=False)
            .squeeze(1)
            .cpu()
            .numpy()
        )

    # Strictly val_idx-only monotonic Platt scaling baked into model buffers
    scale, bias = fit_monotonic_platt(raw_val_logits, y_val_np)
    model.set_platt_calibration(scale, bias)

    val_probs = _sigmoid(scale * raw_val_logits + bias)
    test_probs = _sigmoid(scale * raw_test_logits + bias)
    return model, scaler, val_probs, test_probs


def build_fold_multimodal_25_features(
    vit_embs: np.ndarray,
    X_top15: np.ndarray,
    fit_idx: np.ndarray,
) -> np.ndarray:
    """Fit StandardScaler + PCA(10) on fit_idx ViT embeddings and concat with scaled 15 features."""
    emb_scaler = StandardScaler()
    emb_scaler.fit(vit_embs[fit_idx])
    embs_scaled = emb_scaler.transform(vit_embs)

    pca = PCA(n_components=PCA_COMPONENTS, random_state=SEED)
    pca.fit(embs_scaled[fit_idx])
    embs_pca = pca.transform(embs_scaled)

    tab_scaler = StandardScaler()
    tab_scaler.fit(X_top15[fit_idx])
    tab_scaled = tab_scaler.transform(X_top15)

    return np.hstack([tab_scaled, embs_pca]).astype(np.float64)


def train_embedding_models_fold(
    X_mm25: np.ndarray,
    y: np.ndarray,
    fwd_ret: np.ndarray,
    fold: WalkForwardFold,
    decisive_thresh: float,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Train multimodal_logreg_v2 & multimodal_xgb_v2 on decisive fit_idx, calibrate on val_idx."""
    dec_mask = np.abs(fwd_ret[fold.fit_idx]) >= decisive_thresh
    fit_dec_idx = fold.fit_idx[dec_mask]

    X_fit = X_mm25[fit_dec_idx]
    y_fit = y[fit_dec_idx]
    X_val = X_mm25[fold.val_idx]
    y_val = y[fold.val_idx]
    X_test = X_mm25[fold.test_idx]

    # 1. Multimodal LogReg v2 (strong L2 C=0.05)
    lr = LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=SEED)
    lr.fit(X_fit, y_fit)
    lr_val_raw = _logit(lr.predict_proba(X_val)[:, 1])
    lr_test_raw = _logit(lr.predict_proba(X_test)[:, 1])
    a_lr, b_lr = fit_monotonic_platt(lr_val_raw, y_val)
    p_lr_val = _sigmoid(a_lr * lr_val_raw + b_lr)
    p_lr_test = _sigmoid(a_lr * lr_test_raw + b_lr)

    # 2. Multimodal XGBoost v2 (shallow max_depth=2, reg_lambda=5.0, recency sample weights)
    recency_w = np.linspace(0.5, 1.5, len(fit_dec_idx), dtype=np.float64)
    recency_w = recency_w / recency_w.mean()
    # Combine recency weighting with mild class balancing strictly from fit_dec_idx
    pos_ratio = float((y_fit == 0).sum() / max((y_fit == 1).sum(), 1))
    sample_w = np.where(y_fit == 1, recency_w * pos_ratio, recency_w)

    xgb = XGBClassifier(
        max_depth=2,
        n_estimators=200,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        eval_metric="logloss",
        early_stopping_rounds=25,
        random_state=SEED,
        n_jobs=-1,
        tree_method="hist",
    )
    xgb.fit(
        X_fit,
        y_fit,
        sample_weight=sample_w,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    xgb_val_raw = _logit(xgb.predict_proba(X_val)[:, 1])
    xgb_test_raw = _logit(xgb.predict_proba(X_test)[:, 1])
    a_xgb, b_xgb = fit_monotonic_platt(xgb_val_raw, y_val)
    p_xgb_val = _sigmoid(a_xgb * xgb_val_raw + b_xgb)
    p_xgb_test = _sigmoid(a_xgb * xgb_test_raw + b_xgb)

    return {
        "multimodal_logreg_v2": (p_lr_val, p_lr_test),
        "multimodal_xgb_v2": (p_xgb_val, p_xgb_test),
    }


def run_swing_5d_multimodal(
    df: pd.DataFrame,
    vit_embs: np.ndarray,
    X_top15: np.ndarray,
) -> pd.DataFrame:
    """5-Day Swing Horizon Multi-Modal Check (target_5d, purge_gap=5, 25 multi-modal features)."""
    y5 = df["target_5d"].to_numpy(dtype=np.int64)
    fwd5 = df["fwd_ret_5d"].to_numpy(dtype=np.float64)
    folds_5d = generate_purged_walk_forward_splits(
        df["date"],
        n_splits=5,
        min_train_size=480,
        test_size=140,
        purge_gap=5,
        val_frac=0.15,
    )

    oof_y: list[np.ndarray] = []
    oof_fold: list[np.ndarray] = []
    oof_preds: dict[str, list[np.ndarray]] = {
        "multimodal_logreg_v2": [],
        "multimodal_xgb_v2": [],
        "multimodal_swing_blend_v2": [],
    }

    for fold in folds_5d:
        X_mm25 = build_fold_multimodal_25_features(vit_embs, X_top15, fold.fit_idx)
        res = train_embedding_models_fold(X_mm25, y5, fwd5, fold, decisive_thresh=DECISIVE_RET_5D)
        p_lr_val, p_lr_test = res["multimodal_logreg_v2"]
        p_xgb_val, p_xgb_test = res["multimodal_xgb_v2"]

        blend_val_raw = _logit(0.5 * (p_lr_val + p_xgb_val))
        blend_test_raw = _logit(0.5 * (p_lr_test + p_xgb_test))
        a_b, b_b = fit_monotonic_platt(blend_val_raw, y5[fold.val_idx])
        p_blend_test = _sigmoid(a_b * blend_test_raw + b_b)

        oof_preds["multimodal_logreg_v2"].append(p_lr_test)
        oof_preds["multimodal_xgb_v2"].append(p_xgb_test)
        oof_preds["multimodal_swing_blend_v2"].append(p_blend_test)
        oof_y.append(y5[fold.test_idx])
        oof_fold.append(np.full(len(fold.test_idx), fold.fold, dtype=np.int64))

    y_all = np.concatenate(oof_y)
    fold_all = np.concatenate(oof_fold)

    rows: list[dict[str, Any]] = []
    for name, plist in oof_preds.items():
        p_all = np.concatenate(plist)
        pooled = compute_classification_metrics(y_all, p_all)
        fold_accs = [
            compute_classification_metrics(y_all[fold_all == k], p_all[fold_all == k])["accuracy"]
            for k in range(1, 6)
        ]
        rows.append(
            {
                "horizon": "target_5d",
                "purge_gap": 5,
                "model": name,
                **pooled,
                "accuracy_fold_mean": float(np.mean(fold_accs)),
                "accuracy_fold_std": float(np.std(fold_accs, ddof=1)),
            }
        )

    swing_df = pd.DataFrame(rows)
    swing_df.to_csv(RESULTS_DIR / "swing_5d_multimodal.csv", index=False)
    return swing_df


def compute_conviction_table(oof: pd.DataFrame) -> pd.DataFrame:
    """Compute Conviction-Filtered Accuracy for hybrid_fusion_v2 across 4 confidence tiers."""
    y = oof["target_1d"].to_numpy(dtype=np.int64)
    p = oof["prob_hybrid_fusion_v2"].to_numpy(dtype=np.float64)
    conf = np.abs(p - 0.5)
    q75 = float(np.quantile(conf, 0.75))

    tiers = [
        ("All days (100% coverage)", np.ones(len(p), dtype=bool)),
        ("Active trades (p >= 0.52 or p <= 0.48)", (p >= 0.52) | (p <= 0.48)),
        ("High-conviction (p >= 0.55 or p <= 0.45)", (p >= 0.55) | (p <= 0.45)),
        ("Top-quartile confidence (top 25% |p - 0.5|)", conf >= q75),
    ]

    rows: list[dict[str, Any]] = []
    for tier_name, mask in tiers:
        n_sel = int(mask.sum())
        cov = float(n_sel / len(p) * 100.0)
        if n_sel > 0:
            m = compute_classification_metrics(y[mask], p[mask])
        else:
            m = {
                "n_samples": 0,
                "accuracy": np.nan,
                "precision": np.nan,
                "recall": np.nan,
                "f1": np.nan,
                "mcc": np.nan,
                "roc_auc": np.nan,
                "brier_score": np.nan,
                "ece": np.nan,
            }
        rows.append(
            {
                "model": "hybrid_fusion_v2",
                "tier": tier_name,
                "coverage_pct": round(cov, 2),
                **m,
            }
        )

    conv_df = pd.DataFrame(rows)
    conv_df.to_csv(RESULTS_DIR / "conviction_accuracy.csv", index=False)
    return conv_df


def run_fusion_v2() -> dict[str, Any]:
    """Execute OptionEdge v2 multi-modal upgrade strictly on existing 5 purged folds."""
    t0 = time.perf_counter()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== OptionEdge v2 Multi-Modal Fusion Upgrade (device={device} | {device_name}) ===")

    df = pd.read_parquet(DATASET_PATH).sort_values("date", ascending=True).reset_index(drop=True)
    folds = load_walk_forward_splits(SPLITS_PATH)
    oof = pd.read_parquet(OOF_PATH)

    for col in TOP15_FEATURES:
        assert col in df.columns, f"Missing top-15 feature: {col}"

    X_top15 = df[TOP15_FEATURES].to_numpy(dtype=np.float64)
    y = df["target_1d"].to_numpy(dtype=np.int64)
    fwd_ret = df["fwd_ret_1d"].to_numpy(dtype=np.float64)

    # Extract 192-dim frozen ViT embeddings for all 1,190 w30_plain charts once
    vit_embs = extract_frozen_vit_embeddings(df["date"], PLAIN_CHART_DIR, EMBED_CACHE_PATH, device)

    v2_net_probs: list[np.ndarray] = []
    v2_lr_probs: list[np.ndarray] = []
    v2_xgb_probs: list[np.ndarray] = []
    v2_hybrid_probs: list[np.ndarray] = []

    final_v2_model: OptionEdgeV2Net | None = None
    final_v2_scaler: StandardScaler | None = None

    for fold in folds:
        # 1. OptionEdgeV2Net (frozen ViT + 15 features + decisive fit_idx + Platt calibration)
        v2_model, v2_scaler, p_net_val, p_net_test = train_option_edge_v2_fold(
            vit_embs,
            X_top15,
            y,
            fwd_ret,
            fold,
            device,
            seed=SEED + fold.fold,
        )

        # 2. 25-feature Multi-Modal Embedding models (PCA-10 fit on fit_idx + 15 features)
        X_mm25 = build_fold_multimodal_25_features(vit_embs, X_top15, fold.fit_idx)
        emb_res = train_embedding_models_fold(X_mm25, y, fwd_ret, fold, decisive_thresh=DECISIVE_RET_1D)
        p_lr_val, p_lr_test = emb_res["multimodal_logreg_v2"]
        p_xgb_val, p_xgb_test = emb_res["multimodal_xgb_v2"]

        # 3. Hybrid Fusion v2: calibrated blend of all 3 v2 models (calibrated strictly on val_idx)
        raw_blend_val = _logit((p_net_val + p_lr_val + p_xgb_val) / 3.0)
        raw_blend_test = _logit((p_net_test + p_lr_test + p_xgb_test) / 3.0)
        a_h, b_h = fit_monotonic_platt(raw_blend_val, y[fold.val_idx])
        p_hyb_test = _sigmoid(a_h * raw_blend_test + b_h)

        v2_net_probs.append(p_net_test)
        v2_lr_probs.append(p_lr_test)
        v2_xgb_probs.append(p_xgb_test)
        v2_hybrid_probs.append(p_hyb_test)

        m_net = compute_classification_metrics(y[fold.test_idx], p_net_test)
        m_lr = compute_classification_metrics(y[fold.test_idx], p_lr_test)
        m_xgb = compute_classification_metrics(y[fold.test_idx], p_xgb_test)
        m_hyb = compute_classification_metrics(y[fold.test_idx], p_hyb_test)
        print(
            f"  Fold {fold.fold}/5 | V2Net Acc={m_net['accuracy']:.4f} F1={m_net['f1']:.4f} AUC={m_net['roc_auc']:.4f} | "
            f"MM-LR AUC={m_lr['roc_auc']:.4f} | MM-XGB AUC={m_xgb['roc_auc']:.4f} | "
            f"HybridV2 Acc={m_hyb['accuracy']:.4f} F1={m_hyb['f1']:.4f} AUC={m_hyb['roc_auc']:.4f}"
        )

        if fold.fold == len(folds):
            final_v2_model = v2_model
            final_v2_scaler = v2_scaler

    # Save Fold-5 OptionEdgeV2Net checkpoint + scaler for Phase 5 ONNX export & Predictor
    assert final_v2_model is not None and final_v2_scaler is not None
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    v2_ckpt_path = CHECKPOINT_DIR / "multimodal_fusion_final.pt"
    v2_scaler_path = CHECKPOINT_DIR / "fusion_scaler_v2.joblib"

    torch.save(
        {
            "arch": "OptionEdgeV2Net",
            "state_dict": {k: v.detach().cpu() for k, v in final_v2_model.state_dict().items()},
            "model_kwargs": {"tabular_dim": len(TOP15_FEATURES), "pretrained": False},
            "feature_cols": TOP15_FEATURES,
            "chart_dir": "charts/w30_plain",
            "backbone": "vit_tiny_patch16_224",
            "imagenet_mean": IMAGENET_MEAN,
            "imagenet_std": IMAGENET_STD,
        },
        v2_ckpt_path,
    )
    joblib.dump(final_v2_scaler, v2_scaler_path)
    print(f"\nSaved Fold-5 OptionEdgeV2Net checkpoint: {v2_ckpt_path}")
    print(f"Saved Fold-5 v2 scaler (15 features)   : {v2_scaler_path}")

    # Update multimodal_oof_predictions.parquet with v2 columns (keeping all v1 columns)
    oof["prob_option_edge_v2_net"] = np.concatenate(v2_net_probs)
    oof["prob_multimodal_logreg_v2"] = np.concatenate(v2_lr_probs)
    oof["prob_multimodal_xgb_v2"] = np.concatenate(v2_xgb_probs)
    oof["prob_hybrid_fusion_v2"] = np.concatenate(v2_hybrid_probs)
    assert int(oof.isna().sum().sum()) == 0
    oof.to_parquet(OOF_PATH, index=False)

    # Rebuild full ablation_metrics.csv (v1 + v2 models on identical 700 OOF days)
    model_specs = [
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
    ]

    ablation_rows: list[dict[str, Any]] = []
    for m_name, modality in model_specs:
        col = f"prob_{m_name}"
        pooled = compute_classification_metrics(oof["target_1d"], oof[col])
        fold_ms = [
            compute_classification_metrics(g["target_1d"], g[col])
            for _, g in oof.groupby("fold", sort=True)
        ]
        ablation_rows.append(
            {
                "modality": modality,
                "model": m_name,
                **pooled,
                "accuracy_fold_mean": float(np.mean([fm["accuracy"] for fm in fold_ms])),
                "accuracy_fold_std": float(np.std([fm["accuracy"] for fm in fold_ms], ddof=1)),
                "roc_auc_fold_mean": float(np.nanmean([fm["roc_auc"] for fm in fold_ms])),
                "roc_auc_fold_std": float(np.nanstd([fm["roc_auc"] for fm in fold_ms], ddof=1)),
            }
        )
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(RESULTS_DIR / "ablation_metrics.csv", index=False)

    # Conviction-filtered accuracy table
    conv_df = compute_conviction_table(oof)

    # 5-Day Swing Horizon Multi-Modal Check
    swing_df = run_swing_5d_multimodal(df, vit_embs, X_top15)

    # Also append v2 models into multimodal_regime_metrics.csv
    mm_reg_path = RESULTS_DIR / "multimodal_regime_metrics.csv"
    v1_reg = pd.read_csv(mm_reg_path)
    v1_reg = v1_reg[
        ~v1_reg["model"].isin(
            ["option_edge_v2_net", "multimodal_logreg_v2", "multimodal_xgb_v2", "hybrid_fusion_v2"]
        )
    ]
    v2_reg_rows: list[dict[str, Any]] = []
    for m_name in ["option_edge_v2_net", "multimodal_logreg_v2", "multimodal_xgb_v2", "hybrid_fusion_v2"]:
        col = f"prob_{m_name}"
        for fold_id, g in oof.groupby("fold", sort=True):
            v2_reg_rows.append(
                {
                    "model": m_name,
                    "slice_type": "fold",
                    "slice_value": f"fold_{fold_id}",
                    **compute_classification_metrics(g["target_1d"], g[col]),
                }
            )
        for reg_col in ["regime_vol", "regime_trend"]:
            for reg_val, g in oof.groupby(reg_col, sort=True):
                v2_reg_rows.append(
                    {
                        "model": m_name,
                        "slice_type": reg_col,
                        "slice_value": str(reg_val),
                        **compute_classification_metrics(g["target_1d"], g[col]),
                    }
                )
    pd.concat([v1_reg, pd.DataFrame(v2_reg_rows)], ignore_index=True).to_csv(mm_reg_path, index=False)

    elapsed = time.perf_counter() - t0
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)

    print(f"\n=== OptionEdge v2 Fusion Complete in {elapsed:.2f}s ===")
    print("\n--- Updated ablation_metrics.csv (target_1d, n=700 OOF) ---")
    print(
        ablation_df[
            ["modality", "model", "accuracy", "f1", "mcc", "roc_auc", "brier_score", "ece", "accuracy_fold_std"]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    print("\n--- results/swing_5d_multimodal.csv (target_5d, purge_gap=5, n=700 OOF) ---")
    print(
        swing_df[
            ["horizon", "purge_gap", "model", "accuracy", "f1", "mcc", "roc_auc", "brier_score", "ece", "accuracy_fold_std"]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    print("\n--- results/conviction_accuracy.csv (hybrid_fusion_v2) ---")
    print(
        conv_df[
            ["tier", "n_samples", "coverage_pct", "accuracy", "f1", "mcc", "roc_auc", "brier_score"]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    return {
        "elapsed": elapsed,
        "ablation_df": ablation_df,
        "swing_df": swing_df,
        "conv_df": conv_df,
    }


if __name__ == "__main__":
    run_fusion_v2()
