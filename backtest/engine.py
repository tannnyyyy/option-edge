"""OptionEdge (v4) Institutional Trend-Shield, Long/Short & Real NSE Vertical Spread Backtester.

Strictly causal OOF execution over all 700 test days (2024-01-16 to 2026-11-25) with
position-turnover transaction costing (`abs(pos_t - pos_{t-1}) * cost_bps / 10000`) and
India 6.5% p.a. RBI T-Bill / LiquidBees idle collateral yield:

    1. `option_edge_trend_shield_v4`: Long CE Trend / 6.5% RBI T-Bill Risk-Shield
       driven strictly by OOF `prob_trend_v3` (enter >= 0.55, hold >= 0.45, else cash)
       with backward-looking volatility scaling `clip(0.14 / rv_20d, 0.50, 1.25)`.
    2. `option_edge_long_short_v4`: Trend-Gated Directional CE + PE
       (BUY_CE >= 0.55 hold >= 0.45; BUY_PE <= 0.30 & prob_swing_v3 <= 0.48, exit >= 0.42).
    3. `real_nse_option_spread_v4`: Actual historical NSE 15-35 DTE Bull Call & Bear Put
       Debit Spreads (ATM long + ~2% OTM short, exit on flip or dte <= 4, 10% risk budget,
       15 bps spread slippage per side, 90% collateral in 6.5% RBI T-Bills).
    4. Benchmark `nifty_buy_and_hold` + raw directional OOF models for full transparency.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.db import DEFAULT_DB_PATH, log_backtest_run, log_real_option_trades  # noqa: E402

OOF_PATH = PROJECT_ROOT / "results" / "multimodal_oof_predictions.parquet"
DATASET_PATH = PROJECT_ROOT / "features" / "dataset.parquet"
CHAIN_DIR = Path(
    r"D:\Vishwakarma\TY\EDI\nifty-options-greeks-main\nifty-options-greeks-main\data\chain"
)
RESULTS_DIR = PROJECT_ROOT / "results"

KEY_MODELS = [
    "option_edge_master_signal_v4",
    "option_edge_late_fusion_v4",
    "hybrid_fusion_v2",
    "option_edge_v3_net",
    "hybrid_stacking",
    "hybrid_blend",
    "vit_only",
    "tabular_ensemble",
    "xgboost",
    "logistic_regression",
    "prev_direction_baseline",
]

PRIMARY_CE_THRESH = 0.52
PRIMARY_PE_THRESH = 0.48
ASYM_CE_THRESH = 0.51
ASYM_PE_THRESH = 0.44
PRIMARY_COST_BPS = 5.0

RISK_FREE_ANNUAL = 0.065  # 6.5% p.a. India RBI T-Bill / LiquidBees yield
TARGET_VOL_V4 = 0.14  # 14% p.a. gentle volatility scaling
SPREAD_RISK_BUDGET = 0.10  # 10% equity sleeve in vertical spreads, 90% T-Bill core
SPREAD_SLIPPAGE_BPS = 15.0  # 15 bps spread slippage per side

COST_GRID_BPS = [0.0, 2.0, 5.0, 10.0, 15.0]
THRESHOLD_GRID = [
    ("0.50/0.50 (Always-In)", 0.50, 0.50),
    ("0.52/0.48 (Long/Short)", 0.52, 0.48),
    ("0.55/0.45 (High-Conviction)", 0.55, 0.45),
    ("0.51/0.44 (Trend-Asymmetric)", 0.51, 0.44),
]


def map_prob_to_signal(
    prob_up: float,
    buy_ce_thresh: float = PRIMARY_CE_THRESH,
    buy_pe_thresh: float = PRIMARY_PE_THRESH,
) -> tuple[str, int]:
    """Map predicted P(Up) to ('BUY_CE', +1), ('BUY_PE', -1), or ('NO_TRADE', 0)."""
    if buy_ce_thresh < buy_pe_thresh:
        raise ValueError(
            f"buy_ce_thresh ({buy_ce_thresh}) must be >= buy_pe_thresh ({buy_pe_thresh})"
        )
    if prob_up >= buy_ce_thresh:
        return "BUY_CE", 1
    if prob_up <= buy_pe_thresh:
        return "BUY_PE", -1
    return "NO_TRADE", 0


def map_probs_to_positions(
    probs: np.ndarray | pd.Series,
    buy_ce_thresh: float = PRIMARY_CE_THRESH,
    buy_pe_thresh: float = PRIMARY_PE_THRESH,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized mapping of probability array to (signals, positions)."""
    if buy_ce_thresh < buy_pe_thresh:
        raise ValueError(
            f"buy_ce_thresh ({buy_ce_thresh}) must be >= buy_pe_thresh ({buy_pe_thresh})"
        )
    p = np.asarray(probs, dtype=np.float64)
    pos = np.zeros(len(p), dtype=np.int64)
    sig = np.full(len(p), "NO_TRADE", dtype=object)

    ce_mask = p >= buy_ce_thresh
    pe_mask = (~ce_mask) & (p <= buy_pe_thresh)
    pos[ce_mask] = 1
    sig[ce_mask] = "BUY_CE"
    pos[pe_mask] = -1
    sig[pe_mask] = "BUY_PE"
    return sig, pos


def _summarize_return_series(
    *,
    mode: str,
    strategy: str,
    buy_ce_thresh: float,
    buy_pe_thresh: float,
    cost_bps: float,
    net_ret: np.ndarray,
    positions: np.ndarray,
    turnover: np.ndarray,
    active_trade_returns: np.ndarray | None = None,
    n_trades_override: int | None = None,
    n_ce_override: int | None = None,
    n_pe_override: int | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Compute standardized institutional risk-adjusted metrics from daily net return series."""
    n_days = len(net_ret)
    equity = np.cumprod(1.0 + net_ret)
    running_max = np.maximum.accumulate(np.maximum(equity, 1.0))
    drawdown = equity / running_max - 1.0

    total_return_pct = float((equity[-1] - 1.0) * 100.0) if n_days > 0 else 0.0
    annualized_return_pct = (
        float((equity[-1] ** (252.0 / n_days) - 1.0) * 100.0)
        if (n_days > 0 and equity[-1] > 0)
        else -100.0
    )

    ret_std = float(np.std(net_ret, ddof=1)) if n_days > 1 else 0.0
    sharpe_ratio = (
        float((np.mean(net_ret) / ret_std) * np.sqrt(252.0)) if ret_std > 1e-12 else 0.0
    )

    downside = np.minimum(net_ret, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2)))
    sortino_ratio = (
        float((np.mean(net_ret) / downside_dev) * np.sqrt(252.0))
        if downside_dev > 1e-12
        else 0.0
    )

    max_drawdown_pct = float(np.min(drawdown) * 100.0) if n_days > 0 else 0.0
    calmar_ratio = (
        float(annualized_return_pct / abs(max_drawdown_pct))
        if abs(max_drawdown_pct) > 1e-9
        else 0.0
    )

    active_mask = np.abs(positions) > 1e-9
    n_trades = int(n_trades_override) if n_trades_override is not None else int(active_mask.sum())
    n_ce = int(n_ce_override) if n_ce_override is not None else int((positions > 1e-9).sum())
    n_pe = int(n_pe_override) if n_pe_override is not None else int((positions < -1e-9).sum())
    total_turnover = float(np.sum(turnover))
    exposure_pct = float(active_mask.mean() * 100.0) if n_days > 0 else 0.0

    trade_rets = active_trade_returns if active_trade_returns is not None else net_ret[active_mask]
    if len(trade_rets) > 0:
        win_rate_pct = float((trade_rets > 0.0).mean() * 100.0)
        avg_trade_ret_bps = float(np.mean(trade_rets) * 10000.0)
        gross_wins = float(trade_rets[trade_rets > 0.0].sum())
        gross_losses = float(np.abs(trade_rets[trade_rets < 0.0].sum()))
        profit_factor = (
            float(gross_wins / gross_losses)
            if gross_losses > 1e-12
            else (999.0 if gross_wins > 0.0 else 0.0)
        )
    else:
        win_rate_pct = 0.0
        avg_trade_ret_bps = 0.0
        profit_factor = 0.0

    metrics = {
        "mode": mode,
        "strategy": strategy,
        "buy_ce_thresh": round(float(buy_ce_thresh), 4),
        "buy_pe_thresh": round(float(buy_pe_thresh), 4),
        "cost_bps": round(float(cost_bps), 2),
        "total_return_pct": round(total_return_pct, 4),
        "annualized_return_pct": round(annualized_return_pct, 4),
        "sharpe_ratio": round(sharpe_ratio, 4),
        "sortino_ratio": round(sortino_ratio, 4),
        "max_drawdown_pct": round(max_drawdown_pct, 4),
        "calmar_ratio": round(calmar_ratio, 4),
        "win_rate_pct": round(win_rate_pct, 2),
        "profit_factor": round(profit_factor, 4),
        "n_trades": n_trades,
        "n_ce": n_ce,
        "n_pe": n_pe,
        "total_turnover": round(total_turnover, 2),
        "exposure_pct": round(exposure_pct, 2),
        "avg_trade_ret_bps": round(avg_trade_ret_bps, 3),
    }
    return metrics, equity, drawdown


def simulate_strategy(
    oof_df: pd.DataFrame,
    strategy: str,
    *,
    buy_ce_thresh: float = PRIMARY_CE_THRESH,
    buy_pe_thresh: float = PRIMARY_PE_THRESH,
    cost_bps: float = PRIMARY_COST_BPS,
    mode: str = "long_short",
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Simulate strictly causal turnover-accurate directional strategy or nifty_buy_and_hold."""
    fwd_ret = oof_df["fwd_ret_1d"].to_numpy(dtype=np.float64)
    n_days = len(fwd_ret)

    if mode == "asymmetric" and strategy != "nifty_buy_and_hold":
        buy_ce_thresh = ASYM_CE_THRESH
        buy_pe_thresh = ASYM_PE_THRESH

    if strategy == "nifty_buy_and_hold":
        probs = np.ones(n_days, dtype=np.float64)
        signals = np.full(n_days, "BUY_HOLD", dtype=object)
        positions = np.ones(n_days, dtype=np.float64)
    else:
        col = f"prob_{strategy}"
        if col not in oof_df.columns:
            raise KeyError(f"Missing probability column '{col}' in OOF dataframe")
        probs = oof_df[col].to_numpy(dtype=np.float64)
        signals, pos_int = map_probs_to_positions(probs, buy_ce_thresh, buy_pe_thresh)
        positions = pos_int.astype(np.float64)

    gross_ret = positions * fwd_ret
    prev_pos = np.concatenate(([0.0], positions[:-1])) if n_days > 0 else np.array([], dtype=np.float64)
    turnover = np.abs(positions - prev_pos)
    cost_ret = turnover * (cost_bps / 10000.0)
    net_ret = gross_ret - cost_ret

    metrics, equity, drawdown = _summarize_return_series(
        mode=mode,
        strategy=strategy,
        buy_ce_thresh=buy_ce_thresh,
        buy_pe_thresh=buy_pe_thresh,
        cost_bps=cost_bps,
        net_ret=net_ret,
        positions=positions,
        turnover=turnover,
    )

    daily_df = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(oof_df["date"]).dt.strftime("%Y-%m-%d").values,
            "date": pd.to_datetime(oof_df["date"]).values,
            "fold": oof_df["fold"].to_numpy(dtype=np.int64),
            "regime_vol": oof_df["regime_vol"].values,
            "regime_trend": oof_df["regime_trend"].values,
            "strategy": strategy,
            "prob_up": probs,
            "signal": signals,
            "position": positions.astype(np.int64),
            "weight": positions,
            "turnover": turnover,
            "fwd_ret_1d": fwd_ret,
            "gross_ret": gross_ret,
            "cost_ret": cost_ret,
            "net_ret": net_ret,
            "cum_equity": equity,
            "drawdown": drawdown,
        }
    )
    return metrics, daily_df


def simulate_trend_shield_v4(
    oof_df: pd.DataFrame,
    realized_vol_20d: np.ndarray,
    *,
    cost_bps: float = PRIMARY_COST_BPS,
    risk_free_annual: float = RISK_FREE_ANNUAL,
    target_vol: float = TARGET_VOL_V4,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Strategy 1: Strictly causal Long CE Trend / 6.5% RBI T-Bill Cash Risk-Shield.

    - Enter Long (state = +1) when prob_trend_v3 >= 0.55; hold while >= 0.45.
    - Exit to 6.5% RBI T-Bill Cash Shield (state = 0) when prob_trend_v3 < 0.45.
    - Volatility scaling when active: w_t = clip(0.14 / rv_20d_t, 0.50, 1.25).
    """
    n_days = len(oof_df)
    p_tr = oof_df["prob_trend_v3"].to_numpy(dtype=np.float64)
    fwd_ret = oof_df["fwd_ret_1d"].to_numpy(dtype=np.float64)

    states = np.zeros(n_days, dtype=np.int64)
    signals = np.full(n_days, "NO_TRADE", dtype=object)
    prev_state = 0
    for i in range(n_days):
        pt = p_tr[i]
        if pt >= 0.55 or (prev_state == 1 and pt >= 0.45):
            st = 1
            sig = "BUY_CE"
        else:
            st = 0
            sig = "NO_TRADE"
        states[i] = st
        signals[i] = sig
        prev_state = st

    rv = np.maximum(np.asarray(realized_vol_20d, dtype=np.float64), 0.04)
    vol_w = np.clip(target_vol / rv, 0.50, 1.25)
    positions = states.astype(np.float64) * vol_w

    prev_pos = np.concatenate(([0.0], positions[:-1])) if n_days > 0 else np.array([], dtype=np.float64)
    turnover = np.abs(positions - prev_pos)
    cost_ret = turnover * (cost_bps / 10000.0)
    idle_frac = np.maximum(0.0, 1.0 - np.abs(positions))
    cash_yield = idle_frac * (risk_free_annual / 252.0)

    gross_ret = positions * fwd_ret + cash_yield
    net_ret = gross_ret - cost_ret

    metrics, equity, drawdown = _summarize_return_series(
        mode="institutional_v4",
        strategy="option_edge_trend_shield_v4",
        buy_ce_thresh=0.55,
        buy_pe_thresh=0.45,
        cost_bps=cost_bps,
        net_ret=net_ret,
        positions=positions,
        turnover=turnover,
    )

    daily_df = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(oof_df["date"]).dt.strftime("%Y-%m-%d").values,
            "date": pd.to_datetime(oof_df["date"]).values,
            "fold": oof_df["fold"].to_numpy(dtype=np.int64),
            "regime_vol": oof_df["regime_vol"].values,
            "regime_trend": oof_df["regime_trend"].values,
            "strategy": "option_edge_trend_shield_v4",
            "prob_up": p_tr,
            "signal": signals,
            "state": states,
            "position": np.round(positions * 100).astype(np.int64),
            "weight": positions,
            "turnover": turnover,
            "fwd_ret_1d": fwd_ret,
            "gross_ret": gross_ret,
            "cost_ret": cost_ret,
            "net_ret": net_ret,
            "cum_equity": equity,
            "drawdown": drawdown,
        }
    )
    return metrics, daily_df


def simulate_long_short_v4(
    oof_df: pd.DataFrame,
    realized_vol_20d: np.ndarray,
    *,
    cost_bps: float = PRIMARY_COST_BPS,
    risk_free_annual: float = RISK_FREE_ANNUAL,
    target_vol: float = TARGET_VOL_V4,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Strategy 2: Strictly causal Trend-Gated Directional CE + PE.

    - Enter BUY_CE (+1) when prob_trend_v3 >= 0.55 (hold while >= 0.45).
    - Enter BUY_PE (-1) ONLY when prob_trend_v3 <= 0.30 AND prob_swing_v3 <= 0.48
      (hold short while prob_trend_v3 < 0.42, exit back to cash once >= 0.42).
    - Otherwise 6.5% RBI T-Bill cash (state = 0).
    """
    n_days = len(oof_df)
    p_tr = oof_df["prob_trend_v3"].to_numpy(dtype=np.float64)
    p_sw = oof_df["prob_swing_v3"].to_numpy(dtype=np.float64)
    fwd_ret = oof_df["fwd_ret_1d"].to_numpy(dtype=np.float64)

    states = np.zeros(n_days, dtype=np.int64)
    signals = np.full(n_days, "NO_TRADE", dtype=object)
    prev_state = 0
    for i in range(n_days):
        pt, ps = p_tr[i], p_sw[i]
        if pt >= 0.55 or (prev_state == 1 and pt >= 0.45):
            st = 1
            sig = "BUY_CE"
        elif (pt <= 0.30 and ps <= 0.48) or (prev_state == -1 and pt < 0.42):
            st = -1
            sig = "BUY_PE"
        else:
            st = 0
            sig = "NO_TRADE"
        states[i] = st
        signals[i] = sig
        prev_state = st

    rv = np.maximum(np.asarray(realized_vol_20d, dtype=np.float64), 0.04)
    vol_w = np.clip(target_vol / rv, 0.50, 1.25)
    positions = states.astype(np.float64) * vol_w

    prev_pos = np.concatenate(([0.0], positions[:-1])) if n_days > 0 else np.array([], dtype=np.float64)
    turnover = np.abs(positions - prev_pos)
    cost_ret = turnover * (cost_bps / 10000.0)
    idle_frac = np.maximum(0.0, 1.0 - np.abs(positions))
    cash_yield = idle_frac * (risk_free_annual / 252.0)

    gross_ret = positions * fwd_ret + cash_yield
    net_ret = gross_ret - cost_ret

    metrics, equity, drawdown = _summarize_return_series(
        mode="institutional_v4",
        strategy="option_edge_long_short_v4",
        buy_ce_thresh=0.55,
        buy_pe_thresh=0.30,
        cost_bps=cost_bps,
        net_ret=net_ret,
        positions=positions,
        turnover=turnover,
    )

    daily_df = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(oof_df["date"]).dt.strftime("%Y-%m-%d").values,
            "date": pd.to_datetime(oof_df["date"]).values,
            "fold": oof_df["fold"].to_numpy(dtype=np.int64),
            "regime_vol": oof_df["regime_vol"].values,
            "regime_trend": oof_df["regime_trend"].values,
            "strategy": "option_edge_long_short_v4",
            "prob_up": p_tr,
            "signal": signals,
            "state": states,
            "position": np.round(positions * 100).astype(np.int64),
            "weight": positions,
            "turnover": turnover,
            "fwd_ret_1d": fwd_ret,
            "gross_ret": gross_ret,
            "cost_ret": cost_ret,
            "net_ret": net_ret,
            "cum_equity": equity,
            "drawdown": drawdown,
        }
    )
    return metrics, daily_df


def _load_nse_vertical_spread_lookup(chain_dir: Path = CHAIN_DIR) -> tuple[dict, dict]:
    """Load 2024-2026 liquid NSE contracts and pre-index 15-35 DTE ATM + ~2% OTM spreads."""
    cols = ["date", "expiry", "dte", "strike", "opt_type", "price", "close", "spot", "forward", "liquid"]
    frames = []
    for yr in (2024, 2025, 2026):
        p = chain_dir / f"nifty_options_{yr}.parquet"
        if p.exists():
            df_y = pd.read_parquet(p, columns=cols)
            df_y["date"] = pd.to_datetime(df_y["date"]).dt.normalize()
            df_y["expiry"] = pd.to_datetime(df_y["expiry"]).dt.normalize()
            df_y["px"] = df_y["close"].where(df_y["close"] > 0, df_y["price"])
            frames.append(df_y)
    chain = pd.concat(frames, ignore_index=True)

    date_strs = chain["date"].dt.strftime("%Y-%m-%d").values
    exp_strs = chain["expiry"].dt.strftime("%Y-%m-%d").values
    strikes = chain["strike"].to_numpy(dtype=np.float64)
    otypes = chain["opt_type"].values
    pxs = chain["px"].to_numpy(dtype=np.float64)
    dtes = chain["dte"].to_numpy(dtype=np.int64)

    contract_px: dict[tuple[str, str, float, str], tuple[float, int]] = {}
    for d, e, k, ot, px, dte in zip(date_strs, exp_strs, strikes, otypes, pxs, dtes):
        if np.isfinite(px) and px > 0:
            contract_px[(d, e, float(k), str(ot))] = (float(px), int(dte))

    # Candidate liquid contracts with 15 <= dte <= 35 (with fallback 12 <= dte <= 45)
    liq = chain[(chain["liquid"] == True) & (chain["dte"] >= 12) & (chain["dte"] <= 45) & (chain["px"] > 0.5)].copy()  # noqa: E712
    liq["date_str"] = liq["date"].dt.strftime("%Y-%m-%d")
    liq["exp_str"] = liq["expiry"].dt.strftime("%Y-%m-%d")
    liq["ref"] = liq["forward"].fillna(liq["spot"])

    spread_by_day: dict[tuple[str, str], dict[str, Any]] = {}
    for (d_str, ot), grp in liq.groupby(["date_str", "opt_type"]):
        primary = grp[(grp["dte"] >= 15) & (grp["dte"] <= 35)]
        use_grp = primary if not primary.empty else grp
        # Pick expiry closest to ~25 DTE inside the window (avoids near-term theta cliff)
        exps = use_grp[["exp_str", "dte"]].drop_duplicates().copy()
        exps["dte_dist"] = (exps["dte"] - 25).abs()
        best_exp = str(exps.sort_values("dte_dist").iloc[0]["exp_str"])
        sub = use_grp[use_grp["exp_str"] == best_exp].copy()
        if len(sub) < 2:
            continue

        ref = float(sub["ref"].iloc[0])
        sub["atm_dist"] = (sub["strike"] - ref).abs()
        long_leg = sub.loc[sub["atm_dist"].idxmin()]
        long_k = float(long_leg["strike"])
        long_px = float(long_leg["px"])

        if ot == "CE":
            otm_sub = sub[sub["strike"] > long_k].copy()
            target_k = ref * 1.02
        else:
            otm_sub = sub[sub["strike"] < long_k].copy()
            target_k = ref * 0.98

        if otm_sub.empty:
            continue
        otm_sub["otm_dist"] = (otm_sub["strike"] - target_k).abs()
        short_leg = otm_sub.loc[otm_sub["otm_dist"].idxmin()]
        short_k = float(short_leg["strike"])
        short_px = float(short_leg["px"])

        net_debit = long_px - short_px
        width = abs(long_k - short_k)
        if net_debit <= 2.0 or width <= 0.0 or net_debit >= width:
            continue

        spread_by_day[(str(d_str), str(ot))] = {
            "expiry": best_exp,
            "dte": int(long_leg["dte"]),
            "long_strike": long_k,
            "short_strike": short_k,
            "long_px": long_px,
            "short_px": short_px,
            "net_debit": net_debit,
            "width": width,
        }

    return contract_px, spread_by_day


def simulate_real_nse_vertical_spreads(
    ls_daily: pd.DataFrame,
    *,
    spot_prices: np.ndarray | None = None,
    vix_series: np.ndarray | None = None,
    risk_budget: float = SPREAD_RISK_BUDGET,
    vol_scaled: bool = False,
    slippage_bps: float = SPREAD_SLIPPAGE_BPS,
    risk_free_annual: float = RISK_FREE_ANNUAL,
    preloaded_lookup: tuple[dict, dict] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Strategy 3 & 3b: Real Historical NSE 15-35 DTE Vertical Spreads + RBI T-Bill Core.

    - Flat mode (`vol_scaled=False`, `real_nse_option_spread_v4`):
      Fixed 10% risk sleeve, 90% collateral in 6.5% RBI T-bills (exact v4 benchmark).
    - Volatility-Scaled + Drawdown-Throttled mode (`vol_scaled=True`, `real_nse_option_spread_volscaled_v4`):
      Dynamic VIX-targeted sleeve `base_sleeve = clip(0.06 * (14.0 / vix_close_t), 0.03, 0.075)`.
      Strictly causal Drawdown Throttle: tracks running equity HWM strictly up to entry date `t`;
      if trailing DD <= -10%, halves sleeve (`0.5 * base_sleeve`) until DD recovers above -5%.
      Remaining `1 - sleeve_t` collateral earns 6.5% p.a. RBI T-bill yield.
    """
    contract_px, spread_by_day = (
        preloaded_lookup if preloaded_lookup is not None else _load_nse_vertical_spread_lookup()
    )
    dates = ls_daily["trade_date"].tolist()
    states = ls_daily["state"].to_numpy(dtype=np.int64)
    n_days = len(dates)

    if vol_scaled and vix_series is None:
        raise ValueError("vix_series is required when vol_scaled=True")

    spots = (
        np.asarray(spot_prices, dtype=np.float64)
        if spot_prices is not None
        else np.full(n_days, np.nan, dtype=np.float64)
    )
    vix_arr = np.asarray(vix_series, dtype=np.float64) if vix_series is not None else None

    slip = slippage_bps / 10000.0
    rf_daily = risk_free_annual / 252.0

    cash = 1.0
    hwm = 1.0
    throttled = False
    held: dict[str, Any] | None = None
    daily_equity = np.ones(n_days, dtype=np.float64)
    daily_net_ret = np.zeros(n_days, dtype=np.float64)
    daily_pos = np.zeros(n_days, dtype=np.float64)
    daily_sleeve = np.zeros(n_days, dtype=np.float64)
    daily_turnover = np.zeros(n_days, dtype=np.float64)
    trade_records: list[dict[str, Any]] = []
    prev_equity = 1.0

    for i in range(n_days):
        dt = dates[i]
        desired_state = int(states[i])
        day_turn = 0.0

        # 1. Idle cash / collateral earns 6.5% p.a. RBI T-Bill / LiquidBees yield
        cash *= 1.0 + rf_daily

        # 2. Mark-to-market & exit/roll check for open vertical spread
        if held is not None:
            l_look = contract_px.get((dt, held["expiry"], held["long_strike"], held["opt_type"]))
            s_look = contract_px.get((dt, held["expiry"], held["short_strike"], held["opt_type"]))
            if l_look is not None and s_look is not None:
                cur_val = float(np.clip(l_look[0] - s_look[0], 0.0, held["width"]))
                cur_dte = int(l_look[1])
                held["last_val"] = cur_val
                held["last_dte"] = cur_dte
            else:
                held["last_dte"] = max(0, held["last_dte"] - 1)
                cur_val = held["last_val"]
                cur_dte = held["last_dte"]

            is_last_day = i == n_days - 1
            exit_reason = None
            if is_last_day:
                exit_reason = "end_of_oos"
            elif desired_state != held["dir"]:
                exit_reason = "signal_exit"
            elif cur_dte <= 4:
                exit_reason = "dte_roll"

            if exit_reason is not None:
                exit_val = max(0.0, cur_val * (1.0 - slip))
                spread_ret = max(-1.0, (exit_val / held["entry_debit"]) - 1.0)
                proceeds = held["notional"] * (1.0 + spread_ret)
                port_impact_pct = ((proceeds - held["notional"]) / held["entry_equity"]) * 100.0
                cash += proceeds
                day_turn += held["sleeve_weight"]

                spot_en = float(held["spot_at_entry"])
                spot_ex = float(spots[i]) if np.isfinite(spots[i]) else float(held["long_strike"])
                max_prof = max(0.0, held["width"] - held["entry_debit"])
                breakeven = (
                    held["long_strike"] + held["entry_debit"]
                    if held["opt_type"] == "CE"
                    else held["long_strike"] - held["entry_debit"]
                )

                trade_records.append(
                    {
                        "trade_id": len(trade_records) + 1,
                        "entry_date": held["entry_date"],
                        "exit_date": dt,
                        "expiry_date": held["expiry"],
                        "dte_at_entry": held["dte_entry"],
                        "spread_type": held["spread_type"],
                        "long_strike": held["long_strike"],
                        "short_strike": held["short_strike"],
                        "spot_at_entry": round(spot_en, 2),
                        "spot_at_exit": round(spot_ex, 2),
                        "entry_debit": round(held["entry_debit"], 2),
                        "exit_value": round(exit_val, 2),
                        "max_profit_per_unit": round(max_prof, 2),
                        "breakeven_price": round(breakeven, 2),
                        "sleeve_weight": round(held["sleeve_weight"], 5),
                        "spread_return_pct": round(spread_ret * 100.0, 2),
                        "portfolio_impact_pct": round(port_impact_pct, 4),
                        "holding_days": i - held["entry_idx"],
                        "exit_reason": exit_reason,
                    }
                )
                held = None

        # Update causal pre-entry equity & drawdown throttle state strictly using info <= t
        pre_mtm = (
            held["notional"] * (1.0 + max(-1.0, (held["last_val"] / held["entry_debit"]) - 1.0))
            if held is not None
            else 0.0
        )
        pre_equity = cash + pre_mtm
        hwm = max(hwm, pre_equity)
        trailing_dd = (pre_equity / hwm) - 1.0
        if trailing_dd <= -0.10:
            throttled = True
        elif throttled and trailing_dd > -0.05:
            throttled = False

        # 3. Enter new real 15-35 DTE vertical spread if flat & signal active
        if held is None and desired_state != 0 and i < n_days - 1:
            opt_type = "CE" if desired_state == 1 else "PE"
            sp = spread_by_day.get((dt, opt_type))
            if sp is not None:
                if vol_scaled and vix_arr is not None:
                    vix_t = max(float(vix_arr[i]), 5.0)
                    base_sleeve = float(np.clip(0.06 * (14.0 / vix_t), 0.03, 0.075))
                    sleeve_t = 0.5 * base_sleeve if throttled else base_sleeve
                else:
                    sleeve_t = float(risk_budget)

                entry_debit = sp["net_debit"] * (1.0 + slip)
                notional = cash * sleeve_t
                cash -= notional
                day_turn += sleeve_t
                spot_en = float(spots[i]) if np.isfinite(spots[i]) else float(sp["long_strike"])
                held = {
                    "dir": desired_state,
                    "opt_type": opt_type,
                    "spread_type": "BULL_CALL_SPREAD" if opt_type == "CE" else "BEAR_PUT_SPREAD",
                    "expiry": sp["expiry"],
                    "dte_entry": sp["dte"],
                    "last_dte": sp["dte"],
                    "long_strike": sp["long_strike"],
                    "short_strike": sp["short_strike"],
                    "width": sp["width"],
                    "entry_debit": entry_debit,
                    "last_val": sp["net_debit"],
                    "sleeve_weight": sleeve_t,
                    "notional": notional,
                    "entry_equity": cash + notional,
                    "spot_at_entry": spot_en,
                    "entry_date": dt,
                    "entry_idx": i,
                }

        # 4. Daily total portfolio equity (collateral + MTM vertical spread)
        if held is not None:
            mtm_ret = max(-1.0, (held["last_val"] / held["entry_debit"]) - 1.0)
            mtm_val = held["notional"] * (1.0 + mtm_ret)
            daily_pos[i] = held["dir"] * held["sleeve_weight"]
            daily_sleeve[i] = held["sleeve_weight"]
        else:
            mtm_val = 0.0
            daily_pos[i] = 0.0
            daily_sleeve[i] = 0.0

        cur_equity = cash + mtm_val
        hwm = max(hwm, cur_equity)
        daily_equity[i] = cur_equity
        daily_net_ret[i] = (cur_equity / prev_equity) - 1.0
        daily_turnover[i] = day_turn
        prev_equity = cur_equity

    trades_df = pd.DataFrame(trade_records)
    trade_port_rets = (
        (trades_df["portfolio_impact_pct"].to_numpy(dtype=np.float64) / 100.0)
        if not trades_df.empty
        else np.array([], dtype=np.float64)
    )
    n_ce = int((trades_df["spread_type"] == "BULL_CALL_SPREAD").sum()) if not trades_df.empty else 0
    n_pe = int((trades_df["spread_type"] == "BEAR_PUT_SPREAD").sum()) if not trades_df.empty else 0

    strat_name = "real_nse_option_spread_volscaled_v4" if vol_scaled else "real_nse_option_spread_v4"
    metrics, equity, drawdown = _summarize_return_series(
        mode="real_nse_vertical_spreads",
        strategy=strat_name,
        buy_ce_thresh=0.55,
        buy_pe_thresh=0.30,
        cost_bps=slippage_bps,
        net_ret=daily_net_ret,
        positions=daily_pos,
        turnover=daily_turnover,
        active_trade_returns=trade_port_rets,
        n_trades_override=len(trades_df),
        n_ce_override=n_ce,
        n_pe_override=n_pe,
    )

    daily_df = pd.DataFrame(
        {
            "date": ls_daily["date"].values,
            "cum_equity": equity,
            "drawdown": drawdown,
            "net_ret": daily_net_ret,
            "sleeve_weight": daily_sleeve,
        }
    )
    return metrics, daily_df, trades_df


def run_backtest_suite(
    oof_path: Path = OOF_PATH,
    dataset_path: Path = DATASET_PATH,
    results_dir: Path = RESULTS_DIR,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Run all v4 institutional strategies, real NSE vertical spreads, & cost sensitivity."""
    oof_df = pd.read_parquet(oof_path).sort_values("date", ascending=True).reset_index(drop=True)
    ds_df = pd.read_parquet(dataset_path).sort_values("date", ascending=True).reset_index(drop=True)
    assert len(oof_df) == 700, f"Expected 700 OOF rows, got {len(oof_df)}"

    row_idx = oof_df["row_idx"].to_numpy(dtype=np.int64)
    rv_20d = ds_df.loc[row_idx, "realized_vol_20d"].to_numpy(dtype=np.float64)
    spot_close = ds_df.loc[row_idx, "close"].to_numpy(dtype=np.float64)
    vix_close = ds_df.loc[row_idx, "vix_close"].to_numpy(dtype=np.float64)
    d_start = pd.to_datetime(oof_df["date"]).min().strftime("%Y-%m-%d")
    d_end = pd.to_datetime(oof_df["date"]).max().strftime("%Y-%m-%d")

    avail_models = [m for m in KEY_MODELS if f"prob_{m}" in oof_df.columns]
    all_raw_strategies = avail_models + ["nifty_buy_and_hold"]

    summary_rows: list[dict[str, Any]] = []
    eq_curves = pd.DataFrame(
        {
            "date": pd.to_datetime(oof_df["date"]).values,
            "fold": oof_df["fold"].values,
            "regime_vol": oof_df["regime_vol"].values,
            "regime_trend": oof_df["regime_trend"].values,
        }
    )

    # 1. Strategy 1: option_edge_trend_shield_v4
    ts_metrics, ts_daily = simulate_trend_shield_v4(oof_df, rv_20d, cost_bps=PRIMARY_COST_BPS)
    summary_rows.append(ts_metrics)
    eq_curves["eq_option_edge_trend_shield_v4"] = ts_daily["cum_equity"].values
    eq_curves["dd_option_edge_trend_shield_v4"] = ts_daily["drawdown"].values
    eq_curves["ret_option_edge_trend_shield_v4"] = ts_daily["net_ret"].values

    # 2. Strategy 2: option_edge_long_short_v4
    ls_metrics, ls_daily = simulate_long_short_v4(oof_df, rv_20d, cost_bps=PRIMARY_COST_BPS)
    summary_rows.append(ls_metrics)
    eq_curves["eq_option_edge_long_short_v4"] = ls_daily["cum_equity"].values
    eq_curves["dd_option_edge_long_short_v4"] = ls_daily["drawdown"].values
    eq_curves["ret_option_edge_long_short_v4"] = ls_daily["net_ret"].values

    # 3. Strategy 3: real_nse_option_spread_v4 (flat 10% sleeve — untouched v4 benchmark)
    spread_lookup = _load_nse_vertical_spread_lookup()
    sp_metrics, sp_daily, sp_trades = simulate_real_nse_vertical_spreads(
        ls_daily,
        spot_prices=spot_close,
        vix_series=vix_close,
        vol_scaled=False,
        preloaded_lookup=spread_lookup,
    )
    summary_rows.append(sp_metrics)
    eq_curves["eq_real_nse_option_spread_v4"] = sp_daily["cum_equity"].values
    eq_curves["dd_real_nse_option_spread_v4"] = sp_daily["drawdown"].values
    eq_curves["ret_real_nse_option_spread_v4"] = sp_daily["net_ret"].values

    # 3b. Strategy 3b: real_nse_option_spread_volscaled_v4 (VIX-targeted + DD throttle)
    spv_metrics, spv_daily, spv_trades = simulate_real_nse_vertical_spreads(
        ls_daily,
        spot_prices=spot_close,
        vix_series=vix_close,
        vol_scaled=True,
        preloaded_lookup=spread_lookup,
    )
    summary_rows.append(spv_metrics)
    eq_curves["eq_real_nse_option_spread_volscaled_v4"] = spv_daily["cum_equity"].values
    eq_curves["dd_real_nse_option_spread_volscaled_v4"] = spv_daily["drawdown"].values
    eq_curves["ret_real_nse_option_spread_volscaled_v4"] = spv_daily["net_ret"].values

    # 4. Benchmark + raw directional models at 5 bps/side
    for strat in all_raw_strategies:
        m_ls, d_ls = simulate_strategy(
            oof_df,
            strat,
            buy_ce_thresh=PRIMARY_CE_THRESH,
            buy_pe_thresh=PRIMARY_PE_THRESH,
            cost_bps=PRIMARY_COST_BPS,
            mode="long_short",
        )
        summary_rows.append(m_ls)
        eq_curves[f"eq_{strat}"] = d_ls["cum_equity"].values
        eq_curves[f"dd_{strat}"] = d_ls["drawdown"].values
        if strat == "nifty_buy_and_hold":
            eq_curves["ret_nifty_buy_and_hold"] = d_ls["net_ret"].values

        if strat != "nifty_buy_and_hold":
            m_as, d_as = simulate_strategy(
                oof_df,
                strat,
                buy_ce_thresh=ASYM_CE_THRESH,
                buy_pe_thresh=ASYM_PE_THRESH,
                cost_bps=PRIMARY_COST_BPS,
                mode="asymmetric",
            )
            summary_rows.append(m_as)
            eq_curves[f"eq_asym_{strat}"] = d_as["cum_equity"].values

    summary_df = pd.DataFrame(summary_rows)

    # Trade log for primary trend-shield / long-short strategy
    best_inst_daily = ts_daily if ts_metrics["sharpe_ratio"] >= ls_metrics["sharpe_ratio"] else ls_daily
    trade_log_df = (
        best_inst_daily[best_inst_daily["state"] != 0][
            [
                "trade_date",
                "fold",
                "regime_vol",
                "regime_trend",
                "strategy",
                "prob_up",
                "signal",
                "position",
                "fwd_ret_1d",
                "gross_ret",
                "cost_ret",
                "net_ret",
                "cum_equity",
            ]
        ]
        .reset_index(drop=True)
    )

    # 5. Cost Sensitivity Grid across [0, 2, 5, 10, 15] bps/side
    cost_rows: list[dict[str, Any]] = []
    for bps in COST_GRID_BPS:
        m_ts, _ = simulate_trend_shield_v4(oof_df, rv_20d, cost_bps=bps)
        m_ls, _ = simulate_long_short_v4(oof_df, rv_20d, cost_bps=bps)
        m_sp, _, _ = simulate_real_nse_vertical_spreads(
            ls_daily,
            spot_prices=spot_close,
            vix_series=vix_close,
            vol_scaled=False,
            slippage_bps=bps,
            preloaded_lookup=spread_lookup,
        )
        m_spv, _, _ = simulate_real_nse_vertical_spreads(
            ls_daily,
            spot_prices=spot_close,
            vix_series=vix_close,
            vol_scaled=True,
            slippage_bps=bps,
            preloaded_lookup=spread_lookup,
        )
        cost_rows.extend([m_ts, m_ls, m_sp, m_spv])
        for strat in all_raw_strategies:
            m, _ = simulate_strategy(
                oof_df,
                strat,
                buy_ce_thresh=PRIMARY_CE_THRESH,
                buy_pe_thresh=PRIMARY_PE_THRESH,
                cost_bps=bps,
                mode="long_short",
            )
            cost_rows.append(m)
    cost_df = pd.DataFrame(cost_rows)

    # 6. Threshold Sensitivity at 5 bps/side
    thresh_rows: list[dict[str, Any]] = []
    for label, ce_th, pe_th in THRESHOLD_GRID:
        for strat in avail_models:
            m, _ = simulate_strategy(
                oof_df,
                strat,
                buy_ce_thresh=ce_th,
                buy_pe_thresh=pe_th,
                cost_bps=PRIMARY_COST_BPS,
                mode="asymmetric" if "Asymmetric" in label else "long_short",
            )
            m["threshold_band"] = label
            thresh_rows.append(m)
    thresh_df = pd.DataFrame(thresh_rows)

    # Save CSVs & parquet
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(results_dir / "backtest_summary.csv", index=False)
    eq_curves.to_parquet(results_dir / "backtest_equity_curves.parquet", index=False)
    cost_df.to_csv(results_dir / "backtest_cost_sensitivity.csv", index=False)
    thresh_df.to_csv(results_dir / "backtest_threshold_sensitivity.csv", index=False)
    trade_log_df.to_csv(results_dir / "backtest_trade_log.csv", index=False)
    sp_trades.to_csv(results_dir / "real_option_trades.csv", index=False)
    spv_trades.to_csv(results_dir / "real_option_trades_volscaled.csv", index=False)

    # Log to SQLite (both flat and vol-scaled vertical spread logs)
    n_res, n_tr = log_backtest_run(
        run_tag="v4_phase7_institutional",
        summary_rows=summary_rows,
        trade_rows=trade_log_df.to_dict(orient="records"),
        date_start=d_start,
        date_end=d_end,
        n_days=len(oof_df),
        db_path=db_path,
    )
    n_opt_flat = log_real_option_trades(
        run_tag="v4_flat_10pct",
        trade_rows=sp_trades.to_dict(orient="records"),
        db_path=db_path,
    )
    n_opt_vs = log_real_option_trades(
        run_tag="v4_volscaled_dd",
        trade_rows=spv_trades.to_dict(orient="records"),
        db_path=db_path,
    )

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 240)
    print("=== OptionEdge Phase 7 Institutional & Vol-Scaled NSE Vertical Spread Backtest ===")
    print(f"OOF Period          : {d_start} to {d_end} ({len(oof_df)} trading days)")
    print(
        f"SQLite logged rows  : backtest_results={n_res}, backtest_trades={n_tr}, "
        f"real_option_trades(flat={n_opt_flat}, volscaled={n_opt_vs})"
    )

    cols_show = [
        "mode",
        "strategy",
        "total_return_pct",
        "annualized_return_pct",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown_pct",
        "calmar_ratio",
        "win_rate_pct",
        "profit_factor",
        "n_trades",
        "total_turnover",
        "exposure_pct",
    ]
    headline = summary_df[
        summary_df["strategy"].isin(
            [
                "real_nse_option_spread_volscaled_v4",
                "real_nse_option_spread_v4",
                "option_edge_trend_shield_v4",
                "option_edge_long_short_v4",
                "nifty_buy_and_hold",
                "option_edge_late_fusion_v4",
                "prev_direction_baseline",
            ]
        )
        & summary_df["mode"].isin(["institutional_v4", "real_nse_vertical_spreads", "long_short"])
    ]
    print("\n--- Side-by-Side Comparison (Vol-Scaled vs Flat Spreads vs Trend Shield vs Buy & Hold) ---")
    print(headline[cols_show].to_string(index=False))

    print("\n--- Cost Sensitivity Grid (Total Return %, 0..15 bps/side) ---")
    piv = cost_df.pivot(index="strategy", columns="cost_bps", values="total_return_pct")
    show_order = [
        "real_nse_option_spread_volscaled_v4",
        "real_nse_option_spread_v4",
        "option_edge_trend_shield_v4",
        "option_edge_long_short_v4",
        "nifty_buy_and_hold",
        "option_edge_late_fusion_v4",
        "prev_direction_baseline",
    ]
    print(piv.loc[[s for s in show_order if s in piv.index]].to_string(float_format=lambda x: f"{x:+.2f}%"))

    return {
        "summary_df": summary_df,
        "sp_trades": sp_trades,
        "spv_trades": spv_trades,
    }


if __name__ == "__main__":
    run_backtest_suite()
