"""Phase 7 Dual Explainability Engine: Exact XGBoost TreeSHAP + On-Demand ViT Attention.

1. Exact Local TreeSHAP (zero extra dependencies — uses XGBoost native pred_contribs=True):
   - Fits a regularized Fold-5 XGBoost classifier strictly on Fold-5 `fit_idx`
     (early-stopped strictly on chronological `val_idx`) using the exact Top-20
     Options/Macro/Price features of OptionEdgeV3Net.
   - Extracts mathematically exact Shapley contributions on all 140 unseen Fold-5
     OOF test days (2026-05-05 -> 2026-11-25) and asserts exact additivity (< 1e-4).
   - Saves:
       * `results/fold5_shap_values.parquet` (per-date local waterfall data for Phase 8 UI)
       * `results/shap_global_importance.csv` (global mean-|SHAP| ranked & domain-tagged)

2. On-Demand ViT Attention Overlay Helper:
   - `generate_vit_attention_overlay(image_path, model=None, checkpoint_path=...) -> PIL.Image.Image`
   - Fast reusable helper returning a crisp (224, 224) RGB heatmap overlay for any
     candlestick PNG on demand in Phase 8 Tab 1.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ensemble.fusion_v3 import (  # noqa: E402
    MACRO_V3_COLS,
    OPTIONS_V3_COLS,
    PRICE_V3_COLS,
    TOP20_V3_FEATURES,
)
from inference_opt.export_and_quantize import load_pytorch_fusion_model  # noqa: E402
from models.multimodal_architectures import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from models.walk_forward import load_walk_forward_splits  # noqa: E402

DATASET_PATH = PROJECT_ROOT / "features" / "dataset.parquet"
SPLITS_PATH = PROJECT_ROOT / "results" / "walk_forward_splits.json"
CKPT_PATH = PROJECT_ROOT / "models" / "checkpoints" / "multimodal_fusion_final.pt"
RESULTS_DIR = PROJECT_ROOT / "results"
ATTN_DIR = RESULTS_DIR / "vit_attention_samples"

SEED = 42


def _feature_domain(feat: str) -> str:
    if feat in OPTIONS_V3_COLS:
        return "Options"
    if feat in MACRO_V3_COLS:
        return "Macro/BankNifty"
    if feat in PRICE_V3_COLS:
        return "Price/Technical"
    return "Other"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def compute_fold5_exact_treeshap(
    dataset_path: Path = DATASET_PATH,
    splits_path: Path = SPLITS_PATH,
    results_dir: Path = RESULTS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train Fold-5 XGBoost strictly on fit_idx/val_idx and compute exact TreeSHAP on 140 test days."""
    df = pd.read_parquet(dataset_path).sort_values("date", ascending=True).reset_index(drop=True)
    folds = load_walk_forward_splits(splits_path)
    fold5 = folds[-1]
    assert fold5.fold == 5 and len(fold5.test_idx) == 140

    X = df[TOP20_V3_FEATURES].to_numpy(dtype=np.float64)
    y = df["target_1d"].to_numpy(dtype=np.int64)
    fwd_ret = df["fwd_ret_1d"].to_numpy(dtype=np.float64)

    # Strictly causal Fold-5 fit_idx (decisive >= 0.20% moves) + chronological val_idx early stop
    dec_mask = np.abs(fwd_ret[fold5.fit_idx]) >= 0.0020
    fit_use = fold5.fit_idx[dec_mask]

    recency_w = np.linspace(0.6, 1.4, len(fit_use), dtype=np.float64)
    recency_w = recency_w / recency_w.mean()
    pos_ratio = float((y[fit_use] == 0).sum() / max((y[fit_use] == 1).sum(), 1))
    sample_w = np.where(y[fit_use] == 1, recency_w * pos_ratio, recency_w)

    clf = xgb.XGBClassifier(
        max_depth=3,
        n_estimators=250,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=3.0,
        eval_metric="logloss",
        early_stopping_rounds=25,
        random_state=SEED,
        n_jobs=-1,
        tree_method="hist",
    )
    clf.fit(
        X[fit_use],
        y[fit_use],
        sample_weight=sample_w,
        eval_set=[(X[fold5.val_idx], y[fold5.val_idx])],
        verbose=False,
    )

    booster = clf.get_booster()
    X_test = X[fold5.test_idx]
    dtest = xgb.DMatrix(X_test, feature_names=TOP20_V3_FEATURES)

    # Exact TreeSHAP contributions: last column is the base value (expected log-odds margin)
    contribs = booster.predict(dtest, pred_contribs=True)  # (140, 21)
    raw_margins = booster.predict(dtest, output_margin=True)  # (140,)

    shap_vals = contribs[:, :-1].astype(np.float64)
    base_vals = contribs[:, -1].astype(np.float64)
    reconstructed = shap_vals.sum(axis=1) + base_vals
    max_additivity_err = float(np.max(np.abs(reconstructed - raw_margins)))
    assert max_additivity_err < 1e-4, f"SHAP additivity violated: max_err={max_additivity_err}"

    probs = _sigmoid(raw_margins)

    out_dict: dict[str, Any] = {
        "date": pd.to_datetime(df.loc[fold5.test_idx, "date"]).values,
        "row_idx": fold5.test_idx.astype(np.int64),
        "target_1d": y[fold5.test_idx].astype(np.int64),
        "fwd_ret_1d": fwd_ret[fold5.test_idx].astype(np.float64),
        "base_value": base_vals,
        "raw_margin": raw_margins.astype(np.float64),
        "prob_up": probs,
    }
    for j, feat in enumerate(TOP20_V3_FEATURES):
        out_dict[f"shap_{feat}"] = shap_vals[:, j]
        out_dict[f"val_{feat}"] = X_test[:, j]

    shap_df = pd.DataFrame(out_dict)
    assert len(shap_df) == 140 and int(shap_df.isna().sum().sum()) == 0

    results_dir.mkdir(parents=True, exist_ok=True)
    shap_parquet = results_dir / "fold5_shap_values.parquet"
    shap_df.to_parquet(shap_parquet, index=False)

    # Global Mean-|SHAP| Importance table tagged by domain
    global_rows = []
    for j, feat in enumerate(TOP20_V3_FEATURES):
        col_s = shap_vals[:, j]
        global_rows.append(
            {
                "feature": feat,
                "domain": _feature_domain(feat),
                "mean_abs_shap": float(np.mean(np.abs(col_s))),
                "mean_shap": float(np.mean(col_s)),
                "std_shap": float(np.std(col_s, ddof=1)),
            }
        )
    global_df = pd.DataFrame(global_rows).sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    global_csv = results_dir / "shap_global_importance.csv"
    global_df.to_csv(global_csv, index=False)

    print("=== OptionEdge Phase 7: Exact TreeSHAP Complete ===")
    print(f"Fold-5 OOF rows      : {len(shap_df)} (2026-05-05 -> 2026-11-25)")
    print(f"Max additivity error : {max_additivity_err:.3e} (< 1e-4 assertion PASSED)")
    print(f"Saved local SHAP     : {shap_parquet}")
    print(f"Saved global SHAP    : {global_csv}")
    return shap_df, global_df


def generate_vit_attention_overlay(
    image_path: str | Path,
    model: torch.nn.Module | None = None,
    checkpoint_path: str | Path = CKPT_PATH,
    alpha: float = 0.48,
) -> Image.Image:
    """Compute last-block ViT CLS attention heatmap and alpha-blend onto a (224, 224) RGB PIL Image.

    Accepts an optional pre-loaded `model` (e.g., via `@st.cache_resource` in Phase 8)
    for instant interactive on-demand visual explainability.
    """
    img_p = Path(image_path)
    if not img_p.is_absolute():
        img_p = PROJECT_ROOT / img_p
    if not img_p.exists():
        raise FileNotFoundError(f"Candlestick chart not found: {img_p}")

    if model is None:
        ckpt_p = Path(checkpoint_path)
        if not ckpt_p.is_absolute():
            ckpt_p = PROJECT_ROOT / ckpt_p
        model, _ = load_pytorch_fusion_model(ckpt_p, device="cpu", disable_fused_attn=False)

    device = next(model.parameters()).device

    with Image.open(img_p) as im:
        rgb = im.convert("RGB")
        if rgb.size != (224, 224):
            rgb = rgb.resize((224, 224), Image.Resampling.LANCZOS)
        rgb_np = np.asarray(rgb, dtype=np.float32).copy()  # (224, 224, 3) in [0, 255]

    img_t = torch.from_numpy(rgb_np / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    mean_t = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    img_norm = (img_t - mean_t) / std_t

    with torch.no_grad():
        attn_map = model.extract_last_attention(img_norm)[0].detach().cpu().numpy()  # (224, 224) in [0,1]

    # Map normalized attention through matplotlib 'inferno' colormap -> RGB uint8
    cmap = matplotlib.colormaps["inferno"]
    heat_rgb = (cmap(np.clip(attn_map, 0.0, 1.0))[:, :, :3] * 255.0).astype(np.float32)

    # Weight alpha slightly stronger on high-attention regions so candles stay sharp
    blended = np.clip((1.0 - alpha) * rgb_np + alpha * heat_rgb, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def run_explainability() -> dict[str, Any]:
    """Run Fold-5 exact TreeSHAP extraction and verify on-demand ViT attention overlay."""
    shap_df, global_df = compute_fold5_exact_treeshap()

    sample_chart = PROJECT_ROOT / "charts" / "w30_plain" / "2026-11-25.png"
    overlay_img = generate_vit_attention_overlay(sample_chart)
    assert overlay_img.size == (224, 224) and overlay_img.mode == "RGB"

    ATTN_DIR.mkdir(parents=True, exist_ok=True)
    verify_path = ATTN_DIR / "live_verify_2026-11-25.png"
    overlay_img.save(verify_path, format="PNG")
    print(f"Saved live ViT attention verification PNG: {verify_path} ({overlay_img.size} {overlay_img.mode})")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print("\n--- Top 10 Global Mean-|SHAP| Features (Fold-5 Unseen OOF, n=140) ---")
    print(global_df.head(10).to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    row_last = shap_df[shap_df["date"] == pd.Timestamp("2026-11-25")].iloc[0]
    local_rows = [
        {
            "feature": f,
            "domain": _feature_domain(f),
            "feature_value": float(row_last[f"val_{f}"]),
            "shap_contribution": float(row_last[f"shap_{f}"]),
        }
        for f in TOP20_V3_FEATURES
    ]
    local_df = pd.DataFrame(local_rows).reindex(
        pd.Series([abs(r["shap_contribution"]) for r in local_rows]).sort_values(ascending=False).index
    )
    print(
        f"\n--- Local TreeSHAP Breakdown for 2026-11-25 "
        f"(base={row_last['base_value']:+.4f}, margin={row_last['raw_margin']:+.4f}, P(Up)={row_last['prob_up']:.4f}) ---"
    )
    print(local_df.head(10).to_string(index=False, float_format=lambda x: f"{x:+.5f}"))

    return {"shap_df": shap_df, "global_df": global_df, "verify_path": str(verify_path)}


if __name__ == "__main__":
    run_explainability()
