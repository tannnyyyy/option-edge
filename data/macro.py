"""Phase v3 Global Macro & Inter-Market Lead-Lag Engine for OptionEdge.

Downloads daily history (2021-10-01 to 2026-12-03) via yfinance for:
    - ^NSEBANK (Bank Nifty — same 3:30 PM IST close as NIFTY 50 -> same-day t close valid)
    - ^GSPC (S&P 500), ^IXIC (Nasdaq), ^VIX (CBOE US VIX), INR=X (USD/INR),
      BZ=F (Brent Crude), ^TNX (US 10Y yield) -> ALL strictly shifted by 1 NSE trading
      day (`shift(1)`) relative to NSE date t so ZERO look-ahead leakage can occur.

Also computes strictly forward targets on nifty_merged before aligning onto
features/dataset.parquet (preserving exact 1,190 rows & walk-forward fold indices):
    - `prev_trend_state`: (EMA_5(t) > EMA_15(t)).astype(int)
    - `ema_5_15_spread`:  (EMA_5(t) - EMA_15(t)) / close(t)  [backward feature <= t]
    - `target_trend_next`: (EMA_5(t+1) > EMA_15(t+1)).astype(int)
    - `target_swing_3d_dir`: (fwd_ret_3d > 0).astype(int)
    - `is_big_move_5d`: (abs(fwd_ret_5d) >= 0.01)

Outputs:
    - data/processed/macro_daily.parquet
    - Updated features/dataset.parquet & features/feature_config.json (0 NaNs/Infs)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MERGED_PATH = PROJECT_ROOT / "data" / "processed" / "nifty_merged.parquet"
MACRO_OUT_PATH = PROJECT_ROOT / "data" / "processed" / "macro_daily.parquet"
DATASET_PATH = PROJECT_ROOT / "features" / "dataset.parquet"
CONFIG_PATH = PROJECT_ROOT / "features" / "feature_config.json"

DOWNLOAD_START = "2021-10-01"
DOWNLOAD_END = "2026-12-04"  # inclusive through 2026-12-03

TICKERS = {
    "banknifty": "^NSEBANK",
    "sp500": "^GSPC",
    "nasdaq": "^IXIC",
    "us_vix": "^VIX",
    "usdinr": "INR=X",
    "brent": "BZ=F",
    "us10y": "^TNX",
}

# Global tickers MUST be strictly shifted by 1 NSE session (shift(1))
GLOBAL_LAGGED_KEYS = ["sp500", "nasdaq", "us_vix", "usdinr", "brent", "us10y"]

MACRO_FEATURE_COLS = [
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


def _download_close_series(ticker: str, start: str, end: str) -> pd.Series:
    """Download adjusted/daily close series from yfinance normalized to tz-naive dates."""
    raw = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError(f"yfinance returned empty data for {ticker}")
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"].iloc[:, 0]
    else:
        close = raw["Close"]
    close = close.dropna().copy()
    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    close = close[~close.index.duplicated(keep="last")].sort_index()
    return close.astype(np.float64)


def build_macro_features() -> pd.DataFrame:
    """Download macro series, enforce strict shift(1) anti-leakage, merge onto dataset.parquet."""
    print("=== OptionEdge v3: Downloading Global Macro & Inter-Market Data ===")
    merged = pd.read_parquet(MERGED_PATH).sort_values("date", ascending=True).reset_index(drop=True)
    merged["date"] = pd.to_datetime(merged["date"]).dt.normalize()
    nse_dates = pd.DatetimeIndex(merged["date"])

    raw_series: dict[str, pd.Series] = {}
    for key, ticker in TICKERS.items():
        s = _download_close_series(ticker, DOWNLOAD_START, DOWNLOAD_END)
        raw_series[key] = s
        print(
            f"  Downloaded {ticker:8s} ({key:9s}): {len(s):4d} rows "
            f"[{s.index.min().strftime('%Y-%m-%d')} .. {s.index.max().strftime('%Y-%m-%d')}]"
        )

    # Align every ticker onto the NSE trading calendar via strictly backward forward-fill
    aligned = pd.DataFrame({"date": pd.to_datetime(nse_dates).astype("datetime64[ns]")})
    for key, s in raw_series.items():
        s_df = pd.DataFrame(
            {
                "macro_date": pd.to_datetime(s.index).astype("datetime64[ns]"),
                f"{key}_raw": s.values,
            }
        ).sort_values("macro_date")
        m = pd.merge_asof(
            aligned[["date"]],
            s_df,
            left_on="date",
            right_on="macro_date",
            direction="backward",
        )
        aligned[f"{key}_aligned"] = m[f"{key}_raw"].values

    # Strictly lag ALL non-Indian global tickers by 1 NSE trading session (zero look-ahead!)
    # Bank Nifty (^NSEBANK) closes at exact same 3:30 PM IST timestamp as NIFTY 50 -> same-day close valid
    aligned["banknifty_close"] = aligned["banknifty_aligned"]
    for key in GLOBAL_LAGGED_KEYS:
        aligned[f"{key}_close_lag1"] = aligned[f"{key}_aligned"].shift(1)

    MACRO_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    aligned.to_parquet(MACRO_OUT_PATH, index=False)
    print(f"Saved aligned & strictly lagged macro table: {MACRO_OUT_PATH} ({aligned.shape})")

    # Compute macro features & trend targets on full nifty_merged timeline (so warmup & t+1 have 0 NaNs)
    merged["date"] = pd.to_datetime(merged["date"]).dt.normalize().astype("datetime64[ns]")
    work = merged[["date", "close", "vix_close"]].merge(aligned, on="date", how="left")
    work = work.sort_values("date", ascending=True).reset_index(drop=True)

    nifty_ret_5d = work["close"].pct_change(5)

    # Bank Nifty Indian lead-lag indicators (same-day IST close)
    work["bn_ret_1d"] = work["banknifty_close"].pct_change(1)
    work["bn_ret_5d"] = work["banknifty_close"].pct_change(5)
    work["bn_nifty_rs_5d"] = work["bn_ret_5d"] - nifty_ret_5d
    bn_ratio = work["banknifty_close"] / work["close"]
    work["bn_nifty_ratio_z20"] = (
        bn_ratio - bn_ratio.rolling(20, min_periods=20).mean()
    ) / (bn_ratio.rolling(20, min_periods=20).std() + 1e-8)

    # Global macro indicators — strictly computed from shift(1) lagged closes!
    work["sp500_ret_1d_lag1"] = work["sp500_close_lag1"].pct_change(1)
    work["sp500_ret_5d_lag1"] = work["sp500_close_lag1"].pct_change(5)
    work["nasdaq_ret_1d_lag1"] = work["nasdaq_close_lag1"].pct_change(1)

    work["us_vix_lag1"] = work["us_vix_close_lag1"]
    work["us_vix_chg_1d_lag1"] = work["us_vix_close_lag1"].pct_change(1)
    work["india_us_vix_spread"] = work["vix_close"] - work["us_vix_lag1"]

    work["usdinr_ret_1d_lag1"] = work["usdinr_close_lag1"].pct_change(1)
    work["usdinr_ret_5d_lag1"] = work["usdinr_close_lag1"].pct_change(5)
    work["brent_ret_5d_lag1"] = work["brent_close_lag1"].pct_change(5)
    work["us10y_chg_5d_lag1"] = work["us10y_close_lag1"].diff(5)

    # Short-Term Weekly Options Trend Regime (EMA_5 vs EMA_15)
    ema_5 = work["close"].ewm(span=5, adjust=False).mean()
    ema_15 = work["close"].ewm(span=15, adjust=False).mean()
    work["ema_5_15_spread"] = (ema_5 - ema_15) / work["close"]
    work["prev_trend_state"] = (ema_5 > ema_15).astype(np.int64)
    work["target_trend_next"] = work["prev_trend_state"].shift(-1)

    # Merge strictly onto existing 1,190-row features/dataset.parquet (preserving exact row order & splits!)
    dataset = pd.read_parquet(DATASET_PATH).sort_values("date", ascending=True).reset_index(drop=True)
    dataset["date"] = pd.to_datetime(dataset["date"]).dt.normalize().astype("datetime64[ns]")

    new_cols = MACRO_FEATURE_COLS + ["ema_5_15_spread", "prev_trend_state", "target_trend_next"]
    drop_existing = [c for c in new_cols + ["target_swing_3d_dir", "is_big_move_5d"] if c in dataset.columns]
    if drop_existing:
        dataset = dataset.drop(columns=drop_existing)

    dataset = dataset.merge(work[["date"] + new_cols], on="date", how="left")
    dataset["target_trend_next"] = dataset["target_trend_next"].astype(np.int64)
    dataset["prev_trend_state"] = dataset["prev_trend_state"].astype(np.int64)
    dataset["target_swing_3d_dir"] = (dataset["fwd_ret_3d"] > 0.0).astype(np.int64)
    dataset["is_big_move_5d"] = (dataset["fwd_ret_5d"].abs() >= 0.01).astype(bool)

    # Strict verification: 0 NaNs & 0 Infs across all new macro & target columns
    check_cols = MACRO_FEATURE_COLS + ["ema_5_15_spread", "prev_trend_state", "target_trend_next", "target_swing_3d_dir"]
    arr = dataset[check_cols].to_numpy(dtype=np.float64)
    assert len(dataset) == 1190, f"Expected 1190 rows, got {len(dataset)}"
    assert not np.isnan(arr).any(), f"NaNs found in macro/trend columns: {dataset[check_cols].isna().sum().to_dict()}"
    assert np.isfinite(arr).all(), "Infs found in macro/trend columns!"

    dataset.to_parquet(DATASET_PATH, index=False)

    # Update feature_config.json cleanly (keeping original 41 feature_cols intact + adding macro_cols)
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg["macro_cols"] = MACRO_FEATURE_COLS
    cfg["trend_context_cols"] = ["ema_5_15_spread", "prev_trend_state"]
    cfg["v3_target_cols"] = ["target_1d", "target_3d", "target_5d", "target_trend_next", "target_swing_3d_dir"]
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Report summary stats
    trend_up = float((dataset["target_trend_next"] == 1).mean() * 100.0)
    reversals = int((dataset["target_trend_next"] != dataset["prev_trend_state"]).sum())
    big_5d = int(dataset["is_big_move_5d"].sum())
    print("\n=== OptionEdge v3 Macro & Targets Merge Complete ===")
    print(f"Updated dataset     : {DATASET_PATH} (shape={dataset.shape})")
    print(f"Macro features ({len(MACRO_FEATURE_COLS)}) : {MACRO_FEATURE_COLS}")
    print(f"Macro NaNs / Infs   : 0 / 0")
    print(f"target_trend_next   : Up={trend_up:.2f}%, Down={100-trend_up:.2f}% | Reversal days={reversals} ({reversals/len(dataset)*100:.2f}%)")
    print(f"is_big_move_5d >=1% : {big_5d}/{len(dataset)} days ({big_5d/len(dataset)*100:.2f}%)")
    return dataset


if __name__ == "__main__":
    build_macro_features()
