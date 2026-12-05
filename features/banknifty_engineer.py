"""Step A1 (Part 2b): Zero-Leakage BANKNIFTY Feature Engineering + Symmetric Peer/Macro Alignment.

Mirrors `features/engineer.py` + `data/macro.py` bit-for-bit on `data/processed/banknifty_merged.parquet`:
  - 41 strictly backward-looking Price/Candle, Technical, Volatility/VIX, and Options Microstructure features
  - 14 symmetric Macro/Peer features:
      * Peer-Index Lead-Lag (same 3:30 PM IST close): `nifty_ret_1d`, `nifty_ret_5d`,
        `nifty_bn_rs_5d`, `nifty_bn_ratio_z20`
      * Global Macro (strictly `shift(1)` lagged from `data/processed/macro_daily.parquet`):
        `sp500_ret_1d_lag1`, `sp500_ret_5d_lag1`, `nasdaq_ret_1d_lag1`, `us_vix_lag1`,
        `us_vix_chg_1d_lag1`, `india_us_vix_spread`, `usdinr_ret_1d_lag1`, `usdinr_ret_5d_lag1`,
        `brent_ret_5d_lag1`, `us10y_chg_5d_lag1`
  - Backward-looking regime tags (`regime_vol`, `regime_trend`) & trend state (`ema_5_15_spread`, `prev_trend_state`)
  - Forward returns & targets (`fwd_ret_1d/3d/5d`, `target_1d/3d/5d`, `target_swing_3d_dir`,
    `is_big_move_5d`, `target_trend_next` = EMA_5(t+1) > EMA_15(t+1))

Outputs (strictly isolated from NIFTY 50 files):
  - `features/banknifty_dataset.parquet`
  - `features/banknifty_feature_config.json`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from features.engineer import MIN_CHART_HISTORY, _compute_atr, _compute_rsi  # noqa: E402

BN_MERGED_PATH = PROJECT_ROOT / "data" / "processed" / "banknifty_merged.parquet"
NIFTY_MERGED_PATH = PROJECT_ROOT / "data" / "processed" / "nifty_merged.parquet"
MACRO_DAILY_PATH = PROJECT_ROOT / "data" / "processed" / "macro_daily.parquet"
OUTPUT_DATASET = PROJECT_ROOT / "features" / "banknifty_dataset.parquet"
OUTPUT_CONFIG = PROJECT_ROOT / "features" / "banknifty_feature_config.json"

BN_OPTIONS_V3_COLS = [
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

BN_PRICE_V3_COLS = [
    "gap_open",
    "intraday_range",
    "candle_body",
    "sma_20_ratio",
    "ret_1d",
    "rsi_14",
]

BN_MACRO_FEATURE_COLS = [
    "nifty_ret_1d",
    "nifty_ret_5d",
    "nifty_bn_rs_5d",
    "nifty_bn_ratio_z20",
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

BN_TOP20_FEATURES = BN_OPTIONS_V3_COLS + BN_PRICE_V3_COLS + [
    "nifty_bn_rs_5d",
    "nifty_ret_1d",
    "sp500_ret_1d_lag1",
    "india_us_vix_spread",
    "usdinr_ret_1d_lag1",
]
assert len(BN_TOP20_FEATURES) == 20


def engineer_banknifty_features(
    bn_merged_path: Path = BN_MERGED_PATH,
    nifty_merged_path: Path = NIFTY_MERGED_PATH,
    macro_daily_path: Path = MACRO_DAILY_PATH,
    output_dataset: Path = OUTPUT_DATASET,
    output_config: Path = OUTPUT_CONFIG,
    min_chart_history: int = MIN_CHART_HISTORY,
) -> tuple[pd.DataFrame, dict]:
    """Build strictly zero-leakage Bank Nifty feature dataset & config JSON."""
    for p in (bn_merged_path, nifty_merged_path, macro_daily_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required input: {p}")

    df = pd.read_parquet(bn_merged_path).sort_values("date", ascending=True).reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
    assert df["date"].is_monotonic_increasing and df["date"].is_unique

    # Join NIFTY 50 peer index close (same 3:30 PM IST close) via backward asof on identical calendar
    nifty = pd.read_parquet(nifty_merged_path)[["date", "close"]].rename(columns={"close": "nifty_close"})
    nifty["date"] = pd.to_datetime(nifty["date"]).dt.normalize().astype("datetime64[ns]")
    nifty = nifty.sort_values("date").drop_duplicates("date", keep="last")

    # Join strictly shift(1)-lagged global macro closes from verified macro_daily.parquet
    macro = pd.read_parquet(macro_daily_path).sort_values("date").reset_index(drop=True)
    macro["date"] = pd.to_datetime(macro["date"]).dt.normalize().astype("datetime64[ns]")
    lag_cols = [
        "sp500_close_lag1",
        "nasdaq_close_lag1",
        "us_vix_close_lag1",
        "usdinr_close_lag1",
        "brent_close_lag1",
        "us10y_close_lag1",
    ]
    macro_sub = macro[["date"] + lag_cols].drop_duplicates("date", keep="last")

    df = pd.merge_asof(df, nifty, on="date", direction="backward")
    df = pd.merge_asof(df, macro_sub, on="date", direction="backward")

    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    # 1. Price & Candle features (strictly <= t)
    df["ret_1d"] = close.pct_change(1)
    df["ret_3d"] = close.pct_change(3)
    df["ret_5d"] = close.pct_change(5)
    df["ret_10d"] = close.pct_change(10)
    df["log_ret_1d"] = np.log(close / close.shift(1))
    df["intraday_range"] = (high - low) / close
    df["candle_body"] = (close - open_) / close
    df["gap_open"] = (open_ - close.shift(1)) / close.shift(1)

    # 2. Technical Indicators (strictly <= t)
    df["rsi_14"] = _compute_rsi(close, period=14)
    ema_12 = close.ewm(span=12, min_periods=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, min_periods=26, adjust=False).mean()
    df["macd"] = ema_12 - ema_26
    df["macd_signal"] = df["macd"].ewm(span=9, min_periods=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    ema_10 = close.ewm(span=10, min_periods=10, adjust=False).mean()
    ema_20 = close.ewm(span=20, min_periods=20, adjust=False).mean()
    sma_20 = close.rolling(20, min_periods=20).mean()
    std_20 = close.rolling(20, min_periods=20).std()

    df["ema_10_ratio"] = close / ema_10 - 1.0
    df["ema_20_ratio"] = close / ema_20 - 1.0
    df["sma_20_ratio"] = close / sma_20 - 1.0

    bb_lower = sma_20 - 2.0 * std_20
    bb_upper = sma_20 + 2.0 * std_20
    df["bb_pos_20"] = (close - bb_lower) / (bb_upper - bb_lower + 1e-12)

    atr_14 = _compute_atr(high, low, close, period=14)
    df["atr_14_pct"] = atr_14 / close

    # 3. Volatility & VIX (strictly <= t)
    df["realized_vol_10d"] = df["log_ret_1d"].rolling(10, min_periods=10).std() * np.sqrt(252.0)
    df["realized_vol_20d"] = df["log_ret_1d"].rolling(20, min_periods=20).std() * np.sqrt(252.0)
    df["iv_rv_spread"] = df["atm_iv"] - df["realized_vol_20d"]
    df["vix_chg_1d"] = df["vix_close"].pct_change(1)
    vix_sma10 = df["vix_close"].rolling(10, min_periods=10).mean()
    df["vix_sma10_ratio"] = df["vix_close"] / vix_sma10 - 1.0

    # 4. Options Microstructure (strictly <= t)
    df["pcr_oi_chg_1d"] = df["pcr_oi"].diff(1)
    pcr_mean20 = df["pcr_oi"].rolling(20, min_periods=20).mean()
    pcr_std20 = df["pcr_oi"].rolling(20, min_periods=20).std()
    df["pcr_oi_z20"] = (df["pcr_oi"] - pcr_mean20) / (pcr_std20 + 1e-8)
    df["oi_net_change_ratio"] = (df["oi_change_pe"] - df["oi_change_ce"]) / (
        df["total_oi_ce"] + df["total_oi_pe"] + 1e-8
    )
    df["iv_skew_chg_1d"] = df["iv_skew"].diff(1)
    df["atm_iv_chg_1d"] = df["atm_iv"].diff(1)
    df["gamma_oi_imbalance"] = df["atm_gamma"] * (df["total_oi_ce"] - df["total_oi_pe"])

    # 5. Symmetric NIFTY 50 Peer-Index Lead-Lag + Lagged Global Macro (strictly <= t)
    df["nifty_ret_1d"] = df["nifty_close"].pct_change(1)
    df["nifty_ret_5d"] = df["nifty_close"].pct_change(5)
    df["nifty_bn_rs_5d"] = df["nifty_ret_5d"] - df["ret_5d"]
    nb_ratio = df["nifty_close"] / close
    df["nifty_bn_ratio_z20"] = (
        nb_ratio - nb_ratio.rolling(20, min_periods=20).mean()
    ) / (nb_ratio.rolling(20, min_periods=20).std() + 1e-8)

    df["sp500_ret_1d_lag1"] = df["sp500_close_lag1"].pct_change(1)
    df["sp500_ret_5d_lag1"] = df["sp500_close_lag1"].pct_change(5)
    df["nasdaq_ret_1d_lag1"] = df["nasdaq_close_lag1"].pct_change(1)
    df["us_vix_lag1"] = df["us_vix_close_lag1"]
    df["us_vix_chg_1d_lag1"] = df["us_vix_close_lag1"].pct_change(1)
    df["india_us_vix_spread"] = df["vix_close"] - df["us_vix_lag1"]
    df["usdinr_ret_1d_lag1"] = df["usdinr_close_lag1"].pct_change(1)
    df["usdinr_ret_5d_lag1"] = df["usdinr_close_lag1"].pct_change(5)
    df["brent_ret_5d_lag1"] = df["brent_close_lag1"].pct_change(5)
    df["us10y_chg_5d_lag1"] = df["us10y_close_lag1"].diff(5)

    # 6. Backward-looking Market Regimes & Trend Context (strictly <= t)
    vix_med60 = df["vix_close"].rolling(60, min_periods=20).median()
    df["regime_vol"] = np.where(df["vix_close"] > vix_med60, "high_vol", "low_vol")
    df["regime_trend"] = np.where(close > sma_20, "bull", "bear")

    ema_5 = close.ewm(span=5, adjust=False).mean()
    ema_15 = close.ewm(span=15, adjust=False).mean()
    df["ema_5_15_spread"] = (ema_5 - ema_15) / close
    df["prev_trend_state"] = (ema_5 > ema_15).astype(np.int64)

    # 7. Strictly Forward Returns & Binary Targets (t -> t+h)
    df["fwd_ret_1d"] = close.shift(-1) / close - 1.0
    df["fwd_ret_3d"] = close.shift(-3) / close - 1.0
    df["fwd_ret_5d"] = close.shift(-5) / close - 1.0

    df["target_1d"] = np.where(df["fwd_ret_1d"].notna(), (df["fwd_ret_1d"] > 0).astype(float), np.nan)
    df["target_3d"] = np.where(df["fwd_ret_3d"].notna(), (df["fwd_ret_3d"] > 0).astype(float), np.nan)
    df["target_5d"] = np.where(df["fwd_ret_5d"].notna(), (df["fwd_ret_5d"] > 0).astype(float), np.nan)
    df["target_swing_3d_dir"] = df["target_3d"]
    df["is_big_move_5d"] = (df["fwd_ret_5d"].abs() >= 0.01).astype(bool)
    df["target_trend_next"] = df["prev_trend_state"].shift(-1)

    # Drop intermediate raw close columns from macro join
    df = df.drop(columns=["nifty_close"] + lag_cols)

    base_feature_cols = [
        "vix_close",
        "pcr_oi",
        "pcr_vol",
        "atm_iv",
        "otm_put_iv",
        "otm_call_iv",
        "iv_skew",
        "iv_term_structure",
        "atm_delta_ce",
        "atm_gamma",
        "atm_vega",
        "atm_theta",
        "atm_vanna",
        "ret_1d",
        "ret_3d",
        "ret_5d",
        "ret_10d",
        "log_ret_1d",
        "intraday_range",
        "candle_body",
        "gap_open",
        "rsi_14",
        "macd",
        "macd_signal",
        "macd_hist",
        "ema_10_ratio",
        "ema_20_ratio",
        "sma_20_ratio",
        "bb_pos_20",
        "atr_14_pct",
        "realized_vol_10d",
        "realized_vol_20d",
        "iv_rv_spread",
        "vix_chg_1d",
        "vix_sma10_ratio",
        "pcr_oi_chg_1d",
        "pcr_oi_z20",
        "oi_net_change_ratio",
        "iv_skew_chg_1d",
        "atm_iv_chg_1d",
        "gamma_oi_imbalance",
    ]
    all_feature_cols = base_feature_cols + BN_MACRO_FEATURE_COLS
    regime_cols = ["regime_vol", "regime_trend"]
    forward_return_cols = ["fwd_ret_1d", "fwd_ret_3d", "fwd_ret_5d"]
    target_cols = ["target_1d", "target_3d", "target_5d", "target_swing_3d_dir", "target_trend_next"]

    # Enforce >= 30 bars of prior OHLC history for every kept row
    df = df.iloc[min_chart_history - 1 :].copy()

    required_cols = all_feature_cols + ["ema_5_15_spread", "prev_trend_state"] + regime_cols + forward_return_cols + target_cols
    df = df.dropna(subset=required_cols).reset_index(drop=True)

    for col in target_cols + ["prev_trend_state"]:
        df[col] = df[col].astype(np.int64)

    # Strict zero-NaN / zero-Inf verification
    check_arr = df[all_feature_cols + ["ema_5_15_spread"] + forward_return_cols + target_cols].to_numpy(dtype=np.float64)
    assert not np.isnan(check_arr).any(), "NaN found in banknifty_dataset!"
    assert np.isfinite(check_arr).all(), "Inf found in banknifty_dataset!"
    assert df["date"].is_monotonic_increasing and df["date"].is_unique

    output_dataset.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_dataset, index=False)

    config = {
        "asset": "BANKNIFTY",
        "feature_cols": base_feature_cols,
        "all_feature_cols": all_feature_cols,
        "top20_feature_cols": BN_TOP20_FEATURES,
        "price_features": BN_PRICE_V3_COLS,
        "options_features": BN_OPTIONS_V3_COLS,
        "macro_features": BN_MACRO_FEATURE_COLS,
        "trend_context_cols": ["ema_5_15_spread", "prev_trend_state"],
        "regime_cols": regime_cols,
        "forward_return_cols": forward_return_cols,
        "target_cols": target_cols,
        "meta_cols": ["date", "chart_path"],
        "min_chart_history": min_chart_history,
        "row_count": int(len(df)),
        "date_start": df["date"].min().strftime("%Y-%m-%d"),
        "date_end": df["date"].max().strftime("%Y-%m-%d"),
    }
    output_config.write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("=== Step A1 (2b/4): BANKNIFTY Feature Engineering Complete ===")
    print(f"Saved dataset  : {output_dataset} (shape={df.shape})")
    print(f"Saved config   : {output_config}")
    print(f"Date range     : {config['date_start']} -> {config['date_end']} ({len(df):,} rows)")
    print(f"NaNs / Infs    : 0 / 0 across {len(all_feature_cols)} features + {len(target_cols)} targets")
    for tc in ["target_1d", "target_5d", "target_trend_next"]:
        up_pct = float((df[tc] == 1).mean() * 100.0)
        print(f"  {tc:18s}: Up={up_pct:.2f}% | Down={100.0-up_pct:.2f}%")
    print(f"  regime_trend      : {df['regime_trend'].value_counts().to_dict()}")
    print(f"  regime_vol        : {df['regime_vol'].value_counts().to_dict()}")
    return df, config


if __name__ == "__main__":
    engineer_banknifty_features()
