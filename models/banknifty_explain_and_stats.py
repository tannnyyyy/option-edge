"""Step A2 (Part 3): BANKNIFTY Dual Explainability (Exact TreeSHAP + ViT Attention) & Formal Stat Tests.

1. Exact Native XGBoost TreeSHAP (`pred_contribs=True`) on Fold-5 BANKNIFTY OOF (140 days):
   - Fits strictly on Fold-5 `fit_idx` (decisive >= 0.20% moves, early-stopped on `val_idx`)
     using the exact 20 Bank Nifty Options/Macro/Price features.
   - Asserts `max(|sum(shap_i) + bias - raw_margin|) < 1e-4`.
   - Saves `results/banknifty/fold5_shap_values.parquet` and `results/banknifty/shap_global_importance.csv`.
2. On-Demand ViT Attention Overlay Verification:
   - Generates `results/banknifty/live_verify_2026-11-25.png` using
     `models/checkpoints/banknifty/multimodal_fusion_final.pt` + `charts/banknifty_w30_plain/2026-11-25.png`.
3. Formal Paired Statistical Significance Tests on 700 Bank Nifty OOF Days:
   - Exact McNemar, Paired Diebold-Mariano (NW lag=1), Circular Block-Bootstrap (B=5000, L=5, seed=42).
   - Saves `results/banknifty/statistical_tests.csv`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.explainability import _sigmoid, generate_vit_attention_overlay  # noqa: E402
from models.stat_tests import (  # noqa: E402
    _ann_return,
    _calmar,
    _max_dd_abs,
    _sharpe,
    circular_block_bootstrap_test,
    diebold_mariano_brier_test,
    exact_mcnemar_test,
)
from models.walk_forward import load_walk_forward_splits  # noqa: E402

BN_DATASET_PATH = PROJECT_ROOT / "features" / "banknifty_dataset.parquet"
BN_CONFIG_PATH = PROJECT_ROOT / "features" / "banknifty_feature_config.json"
SPLITS_PATH = PROJECT_ROOT / "results" / "walk_forward_splits.json"
BN_CKPT_PATH = PROJECT_ROOT / "models" / "checkpoints" / "banknifty" / "multimodal_fusion_final.pt"
BN_RESULTS_DIR = PROJECT_ROOT / "results" / "banknifty"
BN_CHART_DIR = PROJECT_ROOT / "charts" / "banknifty_w30_plain"

SEED = 42


def _bn_feature_domain(feat: str, cfg: dict[str, Any]) -> str:
    if feat in cfg["options_features"]:
        return "Options"
    if feat in cfg["macro_features"]:
        return "Macro/NIFTY50"
    if feat in cfg["price_features"]:
        return "Price/Technical"
    return "Other"


def compute_banknifty_treeshap() -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Fit Fold-5 XGBoost strictly on fit_idx/val_idx and compute exact TreeSHAP on 140 test days."""
    df = pd.read_parquet(BN_DATASET_PATH).sort_values("date", ascending=True).reset_index(drop=True)
    cfg = json.loads(BN_CONFIG_PATH.read_text(encoding="utf-8"))
    top20 = list(cfg["top20_feature_cols"])
    folds = load_walk_forward_splits(SPLITS_PATH)
    fold5 = folds[-1]
    assert fold5.fold == 5 and len(fold5.test_idx) == 140

    X = df[top20].to_numpy(dtype=np.float64)
    y = df["target_1d"].to_numpy(dtype=np.int64)
    fwd_ret = df["fwd_ret_1d"].to_numpy(dtype=np.float64)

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
    dtest = xgb.DMatrix(X_test, feature_names=top20)
    contribs = booster.predict(dtest, pred_contribs=True)  # (140, 21)
    raw_margins = booster.predict(dtest, output_margin=True)

    shap_vals = contribs[:, :-1]
    base_vals = contribs[:, -1]
    reconstructed = shap_vals.sum(axis=1) + base_vals
    max_err = float(np.max(np.abs(reconstructed - raw_margins)))
    assert max_err < 1e-4, f"BANKNIFTY TreeSHAP additivity violated: {max_err:.3e}"

    prob_up = _sigmoid(raw_margins)
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df.loc[fold5.test_idx, "date"]).values,
            "row_idx": fold5.test_idx,
            "target_1d": y[fold5.test_idx],
            "fwd_ret_1d": fwd_ret[fold5.test_idx],
            "base_value": base_vals,
            "raw_margin": raw_margins,
            "prob_up": prob_up,
        }
    )
    for j, feat in enumerate(top20):
        out[f"shap_{feat}"] = shap_vals[:, j]
        out[f"val_{feat}"] = X_test[:, j]

    global_rows = []
    for j, feat in enumerate(top20):
        col_s = shap_vals[:, j]
        global_rows.append(
            {
                "feature": feat,
                "domain": _bn_feature_domain(feat, cfg),
                "mean_abs_shap": float(np.mean(np.abs(col_s))),
                "mean_shap": float(np.mean(col_s)),
                "std_shap": float(np.std(col_s, ddof=1)),
            }
        )
    global_df = pd.DataFrame(global_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    BN_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(BN_RESULTS_DIR / "fold5_shap_values.parquet", index=False)
    global_df.to_csv(BN_RESULTS_DIR / "shap_global_importance.csv", index=False)

    print("=== Step A2 (3a/4): BANKNIFTY Exact TreeSHAP Complete ===")
    print(f"Max additivity error : {max_err:.3e} (< 1e-4 PASSED)")
    print("Top-5 Global Mean-|SHAP|:")
    print(global_df.head(5).to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    return out, global_df, max_err


def verify_banknifty_vit_attention() -> Path:
    """Verify on-demand ViT attention overlay on Bank Nifty 2026-11-25."""
    sample_chart = BN_CHART_DIR / "2026-11-25.png"
    img = generate_vit_attention_overlay(sample_chart, checkpoint_path=BN_CKPT_PATH, alpha=0.48)
    assert img.size == (224, 224) and img.mode == "RGB"
    out_png = BN_RESULTS_DIR / "live_verify_2026-11-25.png"
    img.save(out_png)
    print(f"Saved BANKNIFTY ViT attention overlay verification: {out_png} ({img.size} {img.mode})")
    return out_png


def run_banknifty_stat_tests() -> pd.DataFrame:
    """Run exact paired McNemar, Diebold-Mariano (NW lag=1), and Block-Bootstrap on 700 OOF days."""
    oof = pd.read_parquet(BN_RESULTS_DIR / "multimodal_oof_predictions.parquet").sort_values("date").reset_index(drop=True)
    eq = pd.read_parquet(BN_RESULTS_DIR / "backtest_equity_curves.parquet").sort_values("date").reset_index(drop=True)
    assert len(oof) == 700 and len(eq) == 700

    y_1d = oof["target_1d"].to_numpy(dtype=np.int64)
    y_tr = oof["target_trend_next"].to_numpy(dtype=np.int64)
    p_tr = oof["prob_trend_v3"].to_numpy(dtype=np.float64)
    p_pers = oof["prev_trend_state"].to_numpy(dtype=np.float64)
    p_maj_tr = oof["prob_trend_majority"].to_numpy(dtype=np.float64)

    p_hyb2 = oof["prob_hybrid_fusion_v2"].to_numpy(dtype=np.float64)
    p_vit = oof["prob_vit_only"].to_numpy(dtype=np.float64)
    p_v4 = oof["prob_option_edge_late_fusion_v4"].to_numpy(dtype=np.float64)
    p_v3 = oof["prob_hybrid_fusion_v3"].to_numpy(dtype=np.float64)

    rows: list[dict[str, Any]] = []

    # 1. Exact McNemar paired tests
    rows.append(exact_mcnemar_test(y_tr, (p_tr >= 0.5).astype(int), (p_pers >= 0.5).astype(int), "trend_fusion_v3 vs persistence_baseline"))
    rows.append(exact_mcnemar_test(y_tr, (p_tr >= 0.5).astype(int), (p_maj_tr >= 0.5).astype(int), "trend_fusion_v3 vs majority_baseline"))
    rows.append(exact_mcnemar_test(y_1d, (p_hyb2 >= 0.5).astype(int), (p_vit >= 0.5).astype(int), "hybrid_fusion_v2 vs vit_only"))
    rows.append(exact_mcnemar_test(y_1d, (p_v4 >= 0.5).astype(int), (p_v3 >= 0.5).astype(int), "option_edge_late_fusion_v4 vs hybrid_fusion_v3"))

    # 2. Paired Diebold-Mariano Brier tests (NW lag=1)
    rows.append(diebold_mariano_brier_test(y_1d, p_v4, p_v3, "option_edge_late_fusion_v4 vs hybrid_fusion_v3"))
    rows.append(diebold_mariano_brier_test(y_tr, p_tr, p_pers, "trend_fusion_v3 vs persistence_baseline"))

    # 3. Circular Block-Bootstrap (B=5000, L=5, seed=42)
    r_bh = eq["ret_banknifty_buy_and_hold"].to_numpy(dtype=np.float64)
    r_flat = eq["ret_real_nse_option_spread_v4"].to_numpy(dtype=np.float64)
    r_vs = eq["ret_real_nse_option_spread_volscaled_v4"].to_numpy(dtype=np.float64)
    r_ts = eq["ret_option_edge_trend_shield_v4"].to_numpy(dtype=np.float64)

    rows.append(
        circular_block_bootstrap_test(
            r_flat, r_bh, lambda a, b: _ann_return(a) - _ann_return(b),
            "real_nse_option_spread_v4 vs banknifty_buy_and_hold", "Ann. Return Diff (%)",
        )
    )
    rows.append(
        circular_block_bootstrap_test(
            r_flat, r_bh, lambda a, b: _sharpe(a) - _sharpe(b),
            "real_nse_option_spread_v4 vs banknifty_buy_and_hold", "Sharpe Ratio Diff",
        )
    )
    rows.append(
        circular_block_bootstrap_test(
            r_vs, r_bh, lambda a, b: _ann_return(a) - _ann_return(b),
            "real_nse_option_spread_volscaled_v4 vs banknifty_buy_and_hold", "Ann. Return Diff (%)",
        )
    )
    rows.append(
        circular_block_bootstrap_test(
            r_vs, r_bh, lambda a, b: _sharpe(a) - _sharpe(b),
            "real_nse_option_spread_volscaled_v4 vs banknifty_buy_and_hold", "Sharpe Ratio Diff",
        )
    )
    rows.append(
        circular_block_bootstrap_test(
            r_vs, r_bh, lambda a, b: _calmar(a) - _calmar(b),
            "real_nse_option_spread_volscaled_v4 vs banknifty_buy_and_hold", "Calmar Ratio Diff",
        )
    )
    rows.append(
        circular_block_bootstrap_test(
            r_ts, r_bh, lambda a, b: _max_dd_abs(b) - _max_dd_abs(a),
            "option_edge_trend_shield_v4 vs banknifty_buy_and_hold", "Max Drawdown Reduction (pp)",
        )
    )

    stat_df = pd.DataFrame(rows)
    out_csv = BN_RESULTS_DIR / "statistical_tests.csv"
    stat_df.to_csv(out_csv, index=False)
    print("\n=== Step A2 (3b/4): BANKNIFTY Statistical Significance Suite Complete ===")
    print(stat_df[["test_name", "comparison", "metric", "diff_value", "p_value", "significance_badge"]].to_string(index=False))
    return stat_df


def run() -> dict[str, Any]:
    shap_df, global_df, max_err = compute_banknifty_treeshap()
    attn_png = verify_banknifty_vit_attention()
    stat_df = run_banknifty_stat_tests()
    return {"max_err": max_err, "attn_png": str(attn_png), "stat_df": stat_df}


if __name__ == "__main__":
    run()
