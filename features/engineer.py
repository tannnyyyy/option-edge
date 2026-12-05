"""Phase 2 Feature Engineering Pipeline for OptionEdge.

Reads data/processed/nifty_merged.parquet and engineers strictly backward-looking
price, technical, volatility/VIX, and options microstructure features, backward-looking
market regime tags, and strictly forward multi-horizon targets (1d, 3d, 5d).

Outputs:
    - features/dataset.parquet
    - features/feature_config.json
    - SQLite metadata entry in option_edge.db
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

from data.db import DEFAULT_DB_PATH, log_phase2_artifacts  # noqa: E402

INPUT_PARQUET = PROJECT_ROOT / "data" / "processed" / "nifty_merged.parquet"
OUTPUT_DATASET = PROJECT_ROOT / "features" / "dataset.parquet"
OUTPUT_CONFIG = PROJECT_ROOT / "features" / "feature_config.json"

MIN_CHART_HISTORY = 30  # Every kept row must have >= 30 bars [t-29, ..., t]


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder-smoothed RSI using strictly backward-looking EWM."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    return 100.0 - (100.0 / (1.0 + rs))


def _compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder-smoothed Average True Range using strictly backward-looking EWM."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def engineer_features(
    input_path: Path = INPUT_PARQUET,
    output_dataset: Path = OUTPUT_DATASET,
    output_config: Path = OUTPUT_CONFIG,
    db_path: Path = DEFAULT_DB_PATH,
    min_chart_history: int = MIN_CHART_HISTORY,
) -> tuple[pd.DataFrame, dict]:
    """Build the strictly zero-leakage feature dataset and feature_config.json."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input parquet not found: {input_path}")

    df = pd.read_parquet(input_path).sort_values("date", ascending=True).reset_index(drop=True)
    assert df["date"].is_monotonic_increasing, "Input dates must be strictly ascending"
    assert df["date"].is_unique, "Input dates must be unique"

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

    # 5. Backward-looking Market Regime tags (strictly <= t)
    vix_med60 = df["vix_close"].rolling(60, min_periods=20).median()
    df["regime_vol"] = np.where(df["vix_close"] > vix_med60, "high_vol", "low_vol")
    df["regime_trend"] = np.where(close > sma_20, "bull", "bear")

    # 6. Strictly Forward Returns & Binary Targets (t -> t+h)
    df["fwd_ret_1d"] = close.shift(-1) / close - 1.0
    df["fwd_ret_3d"] = close.shift(-3) / close - 1.0
    df["fwd_ret_5d"] = close.shift(-5) / close - 1.0

    df["target_1d"] = np.where(df["fwd_ret_1d"].notna(), (df["fwd_ret_1d"] > 0).astype(float), np.nan)
    df["target_3d"] = np.where(df["fwd_ret_3d"].notna(), (df["fwd_ret_3d"] > 0).astype(float), np.nan)
    df["target_5d"] = np.where(df["fwd_ret_5d"].notna(), (df["fwd_ret_5d"] > 0).astype(float), np.nan)

    # Explicit column groups for feature_config.json
    price_cols = ["open", "high", "low", "close", "volume"]
    raw_flow_cols = [
        "total_oi_ce",
        "total_oi_pe",
        "total_vol_ce",
        "total_vol_pe",
        "oi_change_ce",
        "oi_change_pe",
    ]
    regime_cols = ["regime_vol", "regime_trend"]
    forward_return_cols = ["fwd_ret_1d", "fwd_ret_3d", "fwd_ret_5d"]
    target_cols = ["target_1d", "target_3d", "target_5d"]

    # Numeric ML input features only (stationary / options Greeks & IV / engineered indicators)
    feature_cols = [
        # Phase 1 stationary VIX & options features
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
        # Price & Candle features
        "ret_1d",
        "ret_3d",
        "ret_5d",
        "ret_10d",
        "log_ret_1d",
        "intraday_range",
        "candle_body",
        "gap_open",
        # Technical Indicators
        "rsi_14",
        "macd",
        "macd_signal",
        "macd_hist",
        "ema_10_ratio",
        "ema_20_ratio",
        "sma_20_ratio",
        "bb_pos_20",
        "atr_14_pct",
        # Volatility & VIX
        "realized_vol_10d",
        "realized_vol_20d",
        "iv_rv_spread",
        "vix_chg_1d",
        "vix_sma10_ratio",
        # Options Microstructure
        "pcr_oi_chg_1d",
        "pcr_oi_z20",
        "oi_net_change_ratio",
        "iv_skew_chg_1d",
        "atm_iv_chg_1d",
        "gamma_oi_imbalance",
    ]

    # Enforce >= 30 bars of prior OHLC history for every kept row (index >= 29)
    df = df.iloc[min_chart_history - 1 :].copy()

    # Drop any rows with NaN in features, regimes, forward returns, or targets
    required_cols = feature_cols + regime_cols + forward_return_cols + target_cols
    df = df.dropna(subset=required_cols).reset_index(drop=True)

    # Cast binary targets to int64
    for col in target_cols:
        df[col] = df[col].astype(np.int64)

    # Safety assertions
    feat_values = df[feature_cols].to_numpy(dtype=np.float64)
    assert not np.isnan(feat_values).any(), "NaN values found in feature_cols!"
    assert np.isfinite(feat_values).all(), "Infinite values found in feature_cols!"
    assert df["date"].is_monotonic_increasing, "Dataset dates must be strictly ascending"
    assert df["date"].is_unique, "Dataset dates must be unique"

    # Save dataset and feature config
    output_dataset.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_dataset, index=False)

    config = {
        "feature_cols": feature_cols,
        "price_cols": price_cols,
        "raw_flow_cols": raw_flow_cols,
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

    # Compute summary stats for SQLite logging
    class_balance = {
        col: {
            "up_count": int((df[col] == 1).sum()),
            "down_count": int((df[col] == 0).sum()),
            "up_pct": round(float((df[col] == 1).mean() * 100.0), 2),
            "down_pct": round(float((df[col] == 0).mean() * 100.0), 2),
        }
        for col in target_cols
    }
    regime_distribution = {
        col: {str(k): int(v) for k, v in df[col].value_counts().items()}
        for col in regime_cols
    }

    log_id = log_phase2_artifacts(
        dataset_path=output_dataset,
        feature_config_path=output_config,
        row_count=len(df),
        feature_count=len(feature_cols),
        date_start=config["date_start"],
        date_end=config["date_end"],
        class_balance=class_balance,
        regime_distribution=regime_distribution,
        db_path=db_path,
    )

    print("=== OptionEdge Phase 2 Feature Engineering Complete ===")
    print(f"Saved dataset : {output_dataset}")
    print(f"Saved config  : {output_config}")
    print(f"SQLite log id : {log_id}")
    print(f"Final rows    : {len(df)}")
    print(f"Date range    : {config['date_start']} to {config['date_end']}")
    print(f"Feature count : {len(feature_cols)}")
    return df, config


if __name__ == "__main__":
    engineer_features()
