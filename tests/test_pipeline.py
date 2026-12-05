"""Automated End-to-End Integrity, Anti-Leakage, Strict Causality, Macro Lag & ONNX v4 Test Suite."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backtest.engine import (  # noqa: E402
    _load_nse_vertical_spread_lookup,
    map_prob_to_signal,
    map_probs_to_positions,
    simulate_long_short_v4,
    simulate_real_nse_vertical_spreads,
    simulate_strategy,
    simulate_trend_shield_v4,
)
from data.macro import GLOBAL_LAGGED_KEYS, MACRO_FEATURE_COLS  # noqa: E402
from ensemble.fusion_v3 import TOP20_V3_FEATURES  # noqa: E402
from inference_opt.predictor import OptionEdgePredictor  # noqa: E402
from models.explainability import generate_vit_attention_overlay  # noqa: E402
from models.walk_forward import load_walk_forward_splits  # noqa: E402


def test_no_data_leakage() -> None:
    """Verify strictly monotonic dates, zero train/test overlap, and purge gaps across all 5 folds."""
    df = pd.read_parquet(PROJECT_ROOT / "features" / "dataset.parquet")
    dates = pd.to_datetime(df["date"])
    assert dates.is_monotonic_increasing, "Dataset dates must be strictly ascending"
    assert dates.is_unique, "Dataset dates must be unique"

    folds = load_walk_forward_splits(PROJECT_ROOT / "results" / "walk_forward_splits.json")
    assert len(folds) == 5

    seen_test: set[int] = set()
    for f in folds:
        tr = set(f.train_idx.tolist())
        te = set(f.test_idx.tolist())
        assert tr.isdisjoint(te), f"Fold {f.fold} train/test index overlap!"
        assert seen_test.isdisjoint(te), f"Fold {f.fold} overlapping test windows!"
        seen_test.update(te)

        assert f.train_end_idx + f.purge_gap < f.test_start_idx
        assert f.fit_end_idx + f.purge_gap < f.val_start_idx
        assert dates.iloc[f.train_end_idx] < dates.iloc[f.test_start_idx]
        assert dates.iloc[f.fit_end_idx] < dates.iloc[f.val_start_idx]


def test_macro_zero_lookahead() -> None:
    """Verify all 6 global macro tickers are strictly shifted by 1 NSE trading day (zero look-ahead)."""
    macro = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "macro_daily.parquet")
    macro = macro.sort_values("date", ascending=True).reset_index(drop=True)

    for key in GLOBAL_LAGGED_KEYS:
        aligned = macro[f"{key}_aligned"].to_numpy(dtype=np.float64)
        lagged = macro[f"{key}_close_lag1"].to_numpy(dtype=np.float64)
        assert np.isnan(lagged[0]), f"{key}_close_lag1[0] must be NaN after shift(1)"
        assert np.allclose(lagged[1:], aligned[:-1], equal_nan=True), (
            f"Look-ahead detected: {key}_close_lag1[t] != {key}_aligned[t-1]!"
        )

    assert np.allclose(
        macro["banknifty_close"].to_numpy(dtype=np.float64),
        macro["banknifty_aligned"].to_numpy(dtype=np.float64),
        equal_nan=True,
    )

    ds = pd.read_parquet(PROJECT_ROOT / "features" / "dataset.parquet")
    arr = ds[MACRO_FEATURE_COLS].to_numpy(dtype=np.float64)
    assert not np.isnan(arr).any() and np.isfinite(arr).all()


def test_feature_and_chart_integrity() -> None:
    """Verify 0 NaNs/Infs in features, HOG/ViT arrays, and 1,190 valid (224, 224) RGB PNGs."""
    df = pd.read_parquet(PROJECT_ROOT / "features" / "dataset.parquet")
    cfg = json.loads((PROJECT_ROOT / "features" / "feature_config.json").read_text(encoding="utf-8"))
    feature_cols = cfg["feature_cols"]

    assert len(df) == 1190
    assert len(feature_cols) == 41

    arr = df[feature_cols].to_numpy(dtype=np.float64)
    assert not np.isnan(arr).any() and np.isfinite(arr).all()

    hog = np.load(PROJECT_ROOT / "features" / "hog_features.npy")
    vit = np.load(PROJECT_ROOT / "features" / "vit_embeddings.npy")
    assert hog.shape == (1190, 1764) and np.isfinite(hog).all()
    assert vit.shape == (1190, 192) and np.isfinite(vit).all()

    for chart_dir in ["charts/w30_ema", "charts/w30_plain"]:
        pngs = sorted((PROJECT_ROOT / chart_dir).glob("*.png"))
        assert len(pngs) == 1190
        for idx in np.linspace(0, len(pngs) - 1, 15, dtype=int):
            with Image.open(pngs[idx]) as im:
                assert im.size == (224, 224) and im.mode == "RGB"


def test_signal_mapping_boundaries() -> None:
    """Unit test BUY_CE, BUY_PE, and NO_TRADE boundary behavior."""
    assert map_prob_to_signal(0.60, 0.55, 0.45) == ("BUY_CE", 1)
    assert map_prob_to_signal(0.55, 0.55, 0.45) == ("BUY_CE", 1)
    assert map_prob_to_signal(0.50, 0.55, 0.45) == ("NO_TRADE", 0)
    assert map_prob_to_signal(0.45, 0.55, 0.45) == ("BUY_PE", -1)
    assert map_prob_to_signal(0.30, 0.55, 0.45) == ("BUY_PE", -1)

    sigs, pos = map_probs_to_positions([0.4999, 0.50, 0.5001], 0.50, 0.50)
    assert sigs.tolist() == ["BUY_PE", "BUY_CE", "BUY_CE"]
    assert pos.tolist() == [-1, 1, 1]

    with pytest.raises(ValueError):
        map_prob_to_signal(0.50, buy_ce_thresh=0.45, buy_pe_thresh=0.55)


def test_backtest_cost_monotonicity() -> None:
    """Verify turnover-accurate cost logic (0 cost when holding) and strict cost monotonicity."""
    toy = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=4, freq="B"),
            "fold": [5, 5, 5, 5],
            "regime_vol": ["low_vol"] * 4,
            "regime_trend": ["bull"] * 4,
            "fwd_ret_1d": [0.01, 0.01, 0.01, -0.01],
            "prob_toy": [0.70, 0.70, 0.70, 0.30],
        }
    )
    m, daily = simulate_strategy(toy, "toy", buy_ce_thresh=0.52, buy_pe_thresh=0.48, cost_bps=10.0)
    assert daily["turnover"].tolist() == [1.0, 0.0, 0.0, 2.0]
    assert np.allclose(daily["cost_ret"].to_numpy(), [0.001, 0.0, 0.0, 0.002])
    assert m["total_turnover"] == 3.0

    cost_df = pd.read_csv(PROJECT_ROOT / "results" / "backtest_cost_sensitivity.csv")
    volscaled_checked = 0
    for strat, grp in cost_df.groupby("strategy"):
        g = grp.sort_values("cost_bps")
        rets = g["total_return_pct"].to_numpy(dtype=np.float64)
        turns = g["total_turnover"].to_numpy(dtype=np.float64)
        for i in range(len(rets) - 1):
            if turns[i] <= 0:
                continue
            if strat == "real_nse_option_spread_volscaled_v4":
                # Path-dependent net-equity drawdown throttle can cross its -10% hysteresis
                # boundary at a different trade as slippage changes; verify strict cost
                # monotonicity across every pair with an identical throttle/turnover path.
                if abs(turns[i + 1] - turns[i]) < 1e-6:
                    assert rets[i + 1] <= rets[i] + 1e-9, f"Cost monotonicity violated for {strat}"
                    volscaled_checked += 1
            else:
                assert rets[i + 1] <= rets[i] + 1e-9, f"Cost monotonicity violated for {strat}"
    assert volscaled_checked >= 3, "Expected >=3 constant-trajectory cost pairs for volscaled strategy"


def test_backtest_strict_causality() -> None:
    """Mathematical zero-lookahead proof: scrambling future data after t never changes pos[0..t]."""
    oof = pd.read_parquet(PROJECT_ROOT / "results" / "multimodal_oof_predictions.parquet")
    ds = pd.read_parquet(PROJECT_ROOT / "features" / "dataset.parquet")
    rv = ds.loc[oof["row_idx"].to_numpy(dtype=np.int64), "realized_vol_20d"].to_numpy(dtype=np.float64)

    cutoff = 350
    rng = np.random.default_rng(12345)

    oof_perturbed = oof.copy()
    rv_perturbed = rv.copy()

    # Randomly scramble ALL future returns, probabilities, and volatility strictly after `cutoff`
    future_slice = slice(cutoff + 1, len(oof))
    oof_perturbed.loc[cutoff + 1 :, "fwd_ret_1d"] = rng.permutation(
        oof_perturbed["fwd_ret_1d"].iloc[future_slice].to_numpy()
    )
    oof_perturbed.loc[cutoff + 1 :, "prob_trend_v3"] = rng.permutation(
        oof_perturbed["prob_trend_v3"].iloc[future_slice].to_numpy()
    )
    oof_perturbed.loc[cutoff + 1 :, "prob_swing_v3"] = rng.permutation(
        oof_perturbed["prob_swing_v3"].iloc[future_slice].to_numpy()
    )
    oof_perturbed.loc[cutoff + 1 :, "prob_option_edge_late_fusion_v4"] = rng.permutation(
        oof_perturbed["prob_option_edge_late_fusion_v4"].iloc[future_slice].to_numpy()
    )
    rv_perturbed[future_slice] = rng.permutation(rv_perturbed[future_slice])

    _, ts_orig = simulate_trend_shield_v4(oof, rv)
    _, ts_pert = simulate_trend_shield_v4(oof_perturbed, rv_perturbed)
    assert np.allclose(ts_orig["weight"].iloc[: cutoff + 1], ts_pert["weight"].iloc[: cutoff + 1])

    _, ls_orig = simulate_long_short_v4(oof, rv)
    _, ls_pert = simulate_long_short_v4(oof_perturbed, rv_perturbed)
    assert np.allclose(ls_orig["weight"].iloc[: cutoff + 1], ls_pert["weight"].iloc[: cutoff + 1])

    _, raw_orig = simulate_strategy(oof, "option_edge_late_fusion_v4")
    _, raw_pert = simulate_strategy(oof_perturbed, "option_edge_late_fusion_v4")
    assert np.allclose(raw_orig["weight"].iloc[: cutoff + 1], raw_pert["weight"].iloc[: cutoff + 1])


def test_onnx_predictor_and_parity() -> None:
    """Verify OptionEdgePredictor v3 (20 features, INT8), Fold-5 F1 > 0.55, and FP32 parity < 1e-5."""
    df = pd.read_parquet(PROJECT_ROOT / "features" / "dataset.parquet")
    df["date"] = pd.to_datetime(df["date"])
    row = df[df["date"] == pd.Timestamp("2026-11-25")].iloc[0]

    predictor = OptionEdgePredictor(
        model_path="inference_opt/artifacts/option_edge_int8.onnx",
        scaler_path="models/checkpoints/fusion_scaler_v3.joblib",
    )
    assert len(predictor.feature_cols) == 20

    feat_dict = {col: float(row[col]) for col in predictor.feature_cols}
    res = predictor.predict_single("charts/w30_plain/2026-11-25.png", feat_dict)

    assert 0.0 <= res["prob_up"] <= 1.0 and np.isfinite(res["prob_up"])
    assert res["signal"] in {"BUY_CE", "BUY_PE", "NO_TRADE"}
    assert 0.0 <= res["confidence"] <= 1.0
    assert res["latency_ms"] > 0.0
    assert res["model_precision"] == "INT8"

    f5 = pd.read_parquet(PROJECT_ROOT / "results" / "fold5_quantized_predictions.parquet")
    max_fp32_diff = float(np.max(np.abs(f5["prob_onnx_fp32"] - f5["prob_pytorch_fp32_cpu"])))
    assert max_fp32_diff < 1e-5, f"ONNX FP32 parity drift too large: {max_fp32_diff}"

    bench = pd.read_csv(PROJECT_ROOT / "results" / "inference_benchmark.csv")
    int8_f1 = float(bench[bench["variant"] == "onnx_int8"].iloc[0]["fold5_f1"])
    fp32_f1 = float(bench[bench["variant"] == "onnx_fp32"].iloc[0]["fold5_f1"])
    assert fp32_f1 > 0.55 and int8_f1 > 0.55


def test_sqlite_and_v4_artifacts_logged() -> None:
    """Verify all Phase 1-6 + v4 SQLite tables and CSV artifacts exist and are populated."""
    db_path = PROJECT_ROOT / "option_edge.db"
    assert db_path.exists()

    expected_tables = [
        "dataset_metadata",
        "phase2_artifacts",
        "phase3_benchmarks",
        "phase4_multimodal",
        "phase5_inference_benchmarks",
        "backtest_results",
        "backtest_trades",
        "real_option_trades",
    ]
    with sqlite3.connect(str(db_path)) as conn:
        existing = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        for tbl in expected_tables:
            assert tbl in existing, f"Missing SQLite table: {tbl}"
            count = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            assert count > 0, f"SQLite table {tbl} is empty!"

    for csv_name in [
        "modality_ablation_v3.csv",
        "modality_fusion_weights_v4.csv",
        "trend_regime_metrics.csv",
        "breakout_metrics.csv",
        "real_option_trades.csv",
        "real_option_trades_volscaled.csv",
        "leakage_audit.csv",
        "conviction_accuracy.csv",
        "shap_global_importance.csv",
        "statistical_tests.csv",
    ]:
        df = pd.read_csv(PROJECT_ROOT / "results" / csv_name)
        assert len(df) > 0 and int(df.isna().sum().sum()) == 0


def test_shap_additivity_and_vit_attention() -> None:
    """Verify Fold-5 TreeSHAP additivity (< 1e-4) and on-demand ViT attention (224, 224) RGB image."""
    shap_df = pd.read_parquet(PROJECT_ROOT / "results" / "fold5_shap_values.parquet")
    assert len(shap_df) == 140
    assert int(shap_df.isna().sum().sum()) == 0

    shap_cols = [f"shap_{f}" for f in TOP20_V3_FEATURES]
    reconstructed = shap_df[shap_cols].sum(axis=1).to_numpy(dtype=np.float64) + shap_df[
        "base_value"
    ].to_numpy(dtype=np.float64)
    raw_margin = shap_df["raw_margin"].to_numpy(dtype=np.float64)
    max_err = float(np.max(np.abs(reconstructed - raw_margin)))
    assert max_err < 1e-4, f"SHAP additivity check failed: max_err={max_err}"

    overlay = generate_vit_attention_overlay("charts/w30_plain/2026-11-25.png")
    assert overlay.size == (224, 224)
    assert overlay.mode == "RGB"
    assert (PROJECT_ROOT / "results" / "vit_attention_samples" / "live_verify_2026-11-25.png").exists()


def test_statistical_tests_and_volscaled_causality() -> None:
    """Verify formal stat tests p-values, payoff columns, and strict causality of vol-scaled spreads."""
    stat_df = pd.read_csv(PROJECT_ROOT / "results" / "statistical_tests.csv")
    assert len(stat_df) >= 12
    pvals = stat_df["p_value"].to_numpy(dtype=np.float64)
    assert np.isfinite(pvals).all() and (pvals >= 0.0).all() and (pvals <= 1.0).all()

    with sqlite3.connect(str(PROJECT_ROOT / "option_edge.db")) as conn:
        n_stat = conn.execute("SELECT COUNT(*) FROM phase7_stat_tests").fetchone()[0]
        assert n_stat == len(stat_df)

    required_payoff_cols = {
        "trade_id",
        "entry_date",
        "exit_date",
        "expiry_date",
        "dte_at_entry",
        "spread_type",
        "long_strike",
        "short_strike",
        "spot_at_entry",
        "spot_at_exit",
        "entry_debit",
        "exit_value",
        "max_profit_per_unit",
        "breakeven_price",
        "sleeve_weight",
        "spread_return_pct",
        "portfolio_impact_pct",
        "exit_reason",
    }
    for fn in ["real_option_trades.csv", "real_option_trades_volscaled.csv"]:
        tdf = pd.read_csv(PROJECT_ROOT / "results" / fn)
        assert required_payoff_cols.issubset(set(tdf.columns)), f"Missing payoff columns in {fn}"
        assert len(tdf) > 0

    # Strict causality proof for real_nse_option_spread_volscaled_v4:
    # Perturbing VIX and signals strictly AFTER cutoff must leave sleeve_weight[0..cutoff] identical
    oof = pd.read_parquet(PROJECT_ROOT / "results" / "multimodal_oof_predictions.parquet")
    ds = pd.read_parquet(PROJECT_ROOT / "features" / "dataset.parquet")
    row_idx = oof["row_idx"].to_numpy(dtype=np.int64)
    rv = ds.loc[row_idx, "realized_vol_20d"].to_numpy(dtype=np.float64)
    spot = ds.loc[row_idx, "close"].to_numpy(dtype=np.float64)
    vix = ds.loc[row_idx, "vix_close"].to_numpy(dtype=np.float64)

    cutoff = 350
    rng = np.random.default_rng(777)
    oof_pert = oof.copy()
    vix_pert = vix.copy()
    oof_pert.loc[cutoff + 1 :, "prob_trend_v3"] = rng.permutation(
        oof_pert["prob_trend_v3"].iloc[cutoff + 1 :].to_numpy()
    )
    vix_pert[cutoff + 1 :] = rng.permutation(vix_pert[cutoff + 1 :])

    _, ls_orig = simulate_long_short_v4(oof, rv)
    _, ls_pert = simulate_long_short_v4(oof_pert, rv)

    lookup = _load_nse_vertical_spread_lookup()
    _, d_orig, _ = simulate_real_nse_vertical_spreads(
        ls_orig, spot_prices=spot, vix_series=vix, vol_scaled=True, preloaded_lookup=lookup
    )
    _, d_pert, _ = simulate_real_nse_vertical_spreads(
        ls_pert, spot_prices=spot, vix_series=vix_pert, vol_scaled=True, preloaded_lookup=lookup
    )
    assert np.allclose(d_orig["sleeve_weight"].iloc[: cutoff + 1], d_pert["sleeve_weight"].iloc[: cutoff + 1])
    assert np.allclose(d_orig["cum_equity"].iloc[: cutoff + 1], d_pert["cum_equity"].iloc[: cutoff + 1])


def test_banknifty_validation_and_alignment() -> None:
    """Verify BANKNIFTY Black-76 validation thresholds, 1-to-1 date alignment, 0 NaNs, and HOG/ViT shapes."""
    rep = json.loads(
        (PROJECT_ROOT / "results" / "banknifty" / "data_validation_report.json").read_text(encoding="utf-8")
    )
    assert rep["coverage"]["liquid_pct"] > 35.0
    assert rep["forward_parity_vs_future"]["abs_err_median_bp"] < 10.0
    assert rep["solver_repricing"]["max_abs_error"] < 1e-6
    assert rep["atm_iv_vs_india_vix"]["pearson_corr"] > 0.85

    bn_ds = pd.read_parquet(PROJECT_ROOT / "features" / "banknifty_dataset.parquet")
    nf_ds = pd.read_parquet(PROJECT_ROOT / "features" / "dataset.parquet")
    assert len(bn_ds) == 1190
    assert (pd.to_datetime(bn_ds["date"]) == pd.to_datetime(nf_ds["date"])).all()
    assert int(bn_ds.isna().sum().sum()) == 0

    hog = np.load(PROJECT_ROOT / "features" / "banknifty_hog_features.npy")
    vit = np.load(PROJECT_ROOT / "features" / "banknifty_vit_embeddings.npy")
    assert hog.shape == (1190, 1764) and np.isfinite(hog).all()
    assert vit.shape == (1190, 192) and np.isfinite(vit).all()


def test_banknifty_causality_and_shap() -> None:
    """Verify BANKNIFTY exact TreeSHAP additivity, ViT attention overlay, and strict backtest causality."""
    from backtest.banknifty_engine import load_banknifty_vertical_spread_lookup

    bn_cfg = json.loads((PROJECT_ROOT / "features" / "banknifty_feature_config.json").read_text(encoding="utf-8"))
    top20 = bn_cfg["top20_feature_cols"]
    shap_df = pd.read_parquet(PROJECT_ROOT / "results" / "banknifty" / "fold5_shap_values.parquet")
    assert len(shap_df) == 140

    shap_cols = [f"shap_{f}" for f in top20]
    reconstructed = shap_df[shap_cols].sum(axis=1).to_numpy(dtype=np.float64) + shap_df["base_value"].to_numpy(dtype=np.float64)
    raw_margin = shap_df["raw_margin"].to_numpy(dtype=np.float64)
    assert float(np.max(np.abs(reconstructed - raw_margin))) < 1e-4

    bn_ckpt = PROJECT_ROOT / "models" / "checkpoints" / "banknifty" / "multimodal_fusion_final.pt"
    overlay = generate_vit_attention_overlay("charts/banknifty_w30_plain/2026-11-25.png", checkpoint_path=bn_ckpt)
    assert overlay.size == (224, 224) and overlay.mode == "RGB"
    assert (PROJECT_ROOT / "results" / "banknifty" / "live_verify_2026-11-25.png").exists()

    # Mathematical causality proof on BANKNIFTY vol-scaled real NSE spreads
    oof = pd.read_parquet(PROJECT_ROOT / "results" / "banknifty" / "multimodal_oof_predictions.parquet")
    ds = pd.read_parquet(PROJECT_ROOT / "features" / "banknifty_dataset.parquet")
    row_idx = oof["row_idx"].to_numpy(dtype=np.int64)
    rv = ds.loc[row_idx, "realized_vol_20d"].to_numpy(dtype=np.float64)
    spot = ds.loc[row_idx, "close"].to_numpy(dtype=np.float64)
    vix = ds.loc[row_idx, "vix_close"].to_numpy(dtype=np.float64)

    cutoff = 350
    rng = np.random.default_rng(999)
    oof_pert = oof.copy()
    vix_pert = vix.copy()
    oof_pert.loc[cutoff + 1 :, "prob_trend_v3"] = rng.permutation(
        oof_pert["prob_trend_v3"].iloc[cutoff + 1 :].to_numpy()
    )
    vix_pert[cutoff + 1 :] = rng.permutation(vix_pert[cutoff + 1 :])

    _, ls_orig = simulate_long_short_v4(oof, rv)
    _, ls_pert = simulate_long_short_v4(oof_pert, rv)
    bn_lookup = load_banknifty_vertical_spread_lookup()
    _, d_orig, _ = simulate_real_nse_vertical_spreads(
        ls_orig, spot_prices=spot, vix_series=vix, vol_scaled=True, preloaded_lookup=bn_lookup
    )
    _, d_pert, _ = simulate_real_nse_vertical_spreads(
        ls_pert, spot_prices=spot, vix_series=vix_pert, vol_scaled=True, preloaded_lookup=bn_lookup
    )
    assert np.allclose(d_orig["sleeve_weight"].iloc[: cutoff + 1], d_pert["sleeve_weight"].iloc[: cutoff + 1])
    assert np.allclose(d_orig["cum_equity"].iloc[: cutoff + 1], d_pert["cum_equity"].iloc[: cutoff + 1])


def test_banknifty_onnx_and_cross_index() -> None:
    """Verify BANKNIFTY OptionEdgePredictor INT8 live scoring, cross_index_summary.csv, and SQLite isolation."""
    predictor = OptionEdgePredictor(
        model_path="inference_opt/artifacts/banknifty/option_edge_int8.onnx",
        scaler_path="models/checkpoints/banknifty/fusion_scaler_v3.joblib",
        feature_config_path="features/banknifty_feature_config.json",
    )
    ds = pd.read_parquet(PROJECT_ROOT / "features" / "banknifty_dataset.parquet")
    ds["date"] = pd.to_datetime(ds["date"])
    row = ds[ds["date"] == pd.Timestamp("2026-11-25")].iloc[0]
    feats = {c: float(row[c]) for c in predictor.feature_cols}
    out = predictor.predict_single("charts/banknifty_w30_plain/2026-11-25.png", feats)
    assert 0.0 <= out["prob_up"] <= 1.0
    assert out["signal"] in {"BUY_CE", "BUY_PE", "NO_TRADE"}
    assert out["model_precision"] == "INT8"

    q_df = pd.read_parquet(PROJECT_ROOT / "results" / "banknifty" / "fold5_quantized_predictions.parquet")
    assert len(q_df) == 140
    corr = float(np.corrcoef(q_df["prob_pytorch_fp32_cpu"], q_df["prob_onnx_int8"])[0, 1])
    assert corr > 0.90, f"Low BANKNIFTY INT8 parity corr: {corr}"

    cross_df = pd.read_csv(PROJECT_ROOT / "results" / "cross_index_summary.csv")
    assert set(["Category", "Metric", "NIFTY 50", "BANKNIFTY"]).issubset(set(cross_df.columns))
    assert len(cross_df) >= 15

    with sqlite3.connect(str(PROJECT_ROOT / "option_edge.db")) as conn:
        for tbl in ["banknifty_validation_reports", "banknifty_backtest_results", "banknifty_real_option_trades"]:
            cnt = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            assert cnt > 0, f"Empty SQLite table {tbl}"


def test_stress_grid_and_crash_audit() -> None:
    """Verify 30-row parameter stress grid (monotonic slippage) and 24-row named crash-window audit."""
    grid = pd.read_csv(PROJECT_ROOT / "results" / "stress_test_grid.csv")
    assert len(grid) == 30, f"Expected 30 rows (2x5x3), got {len(grid)}"
    assert int(grid.isna().sum().sum()) == 0
    assert set(grid["index"].unique()) == {"NIFTY 50", "BANKNIFTY"}

    # Strict monotonic slippage degradation across 15 -> 25 -> 35 bps for every (index, base_sleeve)
    for (idx_name, sleeve), grp in grid.groupby(["index", "base_sleeve"]):
        g = grp.sort_values("slippage_bps")
        rets = g["total_return_pct"].to_numpy(dtype=np.float64)
        for i in range(len(rets) - 1):
            assert rets[i + 1] <= rets[i] + 1e-9, f"Slippage monotonicity violated for {idx_name} sleeve={sleeve}"

    crash = pd.read_csv(PROJECT_ROOT / "results" / "crash_window_audit.csv")
    assert len(crash) == 24, f"Expected 24 rows (2x3x4), got {len(crash)}"
    assert int(crash.isna().sum().sum()) == 0
    assert set(crash["index"].unique()) == {"NIFTY 50", "BANKNIFTY"}


def test_paper_assets_and_live_module() -> None:
    """Verify all 7 PNG + 7 PDF figures, 5 IEEE .tex tables, and offline live_session helpers."""
    from inference_opt.live_session import (
        compute_live_features_from_frames,
        get_latest_options_baseline,
        render_plain_chart_in_memory,
    )

    fig_dir = PROJECT_ROOT / "paper_assets" / "figures"
    tab_dir = PROJECT_ROOT / "paper_assets" / "tables"

    expected_figs = [
        "fig1_iv_smile_cross_index",
        "fig2_walk_forward_leakage",
        "fig3_modality_weights_and_shap",
        "fig4_trend_and_ablation",
        "fig5_equity_drawdown_crash",
        "fig6_stress_plateau_heatmap",
        "fig7_onnx_pareto_frontier",
    ]
    for stem in expected_figs:
        png_p = fig_dir / f"{stem}.png"
        pdf_p = fig_dir / f"{stem}.pdf"
        assert png_p.exists() and png_p.stat().st_size > 10_000, f"Missing/tiny PNG: {png_p}"
        assert pdf_p.exists() and pdf_p.stat().st_size > 5_000, f"Missing/tiny PDF: {pdf_p}"
        with Image.open(png_p) as im:
            assert im.width >= 1200 and im.height >= 600, f"Low-res figure {png_p}: {im.size}"
        assert pdf_p.read_bytes()[:4] == b"%PDF"

    expected_tabs = [
        "table1_cross_index_summary.tex",
        "table2_modality_ablation.tex",
        "table3_statistical_significance.tex",
        "table4_backtest_and_crashes.tex",
        "table5_onnx_benchmark.tex",
    ]
    for tname in expected_tabs:
        tp = tab_dir / tname
        assert tp.exists() and tp.stat().st_size > 200
        txt = tp.read_text(encoding="utf-8")
        assert "\\begin{table}" in txt and "\\bottomrule" in txt

    # Offline unit test of live_session feature alignment & in-memory 224x224 chart rendering
    nf = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "nifty_merged.parquet").tail(60).reset_index(drop=True)
    bn = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "banknifty_merged.parquet").tail(60).reset_index(drop=True)
    mac = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "macro_daily.parquet").tail(60).reset_index(drop=True)
    vix_df = nf[["date", "vix_close"]].rename(columns={"vix_close": "close"})
    macro_frames = {
        k: mac[["date", f"{k}_aligned"]].rename(columns={f"{k}_aligned": "close"})
        for k in ["sp500", "nasdaq", "us_vix", "usdinr", "brent", "us10y"]
    }
    base_opts = get_latest_options_baseline("NIFTY 50")
    feats, ohlc_30, tel = compute_live_features_from_frames(
        target_df=nf,
        peer_df=bn,
        vix_df=vix_df,
        macro_frames=macro_frames,
        base_options_row=base_opts,
        index_name="NIFTY 50",
        custom_options_overrides={"pcr_oi": 1.15},
    )
    assert len(feats) == 20
    assert all(np.isfinite(list(feats.values())))
    assert feats["pcr_oi"] == pytest.approx(1.15)
    assert len(ohlc_30) == 30 and tel["n_sessions_fetched"] == 60

    img = render_plain_chart_in_memory(ohlc_30)
    assert img.size == (224, 224) and img.mode == "RGB"
    assert float(np.asarray(img, dtype=np.float32).std()) > 5.0
