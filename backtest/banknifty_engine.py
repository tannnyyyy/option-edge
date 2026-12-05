"""Step A2 (Part 2): Frozen-Rule BANKNIFTY Institutional & Real 15-35 DTE NSE Vertical Spreads Backtest.

Reuses the EXACT frozen causal backtesting functions from `backtest/engine.py`
(`simulate_trend_shield_v4`, `simulate_long_short_v4`, `simulate_real_nse_vertical_spreads`,
`simulate_strategy`) with ZERO hyperparameter or threshold retuning on BANKNIFTY:
  - 700 strictly OOF trading days (2024-01-16 -> 2026-11-25)
  - Real 2024-2026 solved BANKNIFTY chains (`data/processed/banknifty_chain/banknifty_options_YYYY.parquet`)
  - 15-35 DTE ~2% OTM Bull Call / Bear Put debit spreads, roll at `dte <= 4`, `15 bps/side` slippage
  - Flat 10% sleeve (`real_nse_option_spread_v4`) AND VIX-targeted drawdown-throttled sleeve
    (`real_nse_option_spread_volscaled_v4`: `clip(0.06*(14.0/VIX), 0.03, 0.075)`, `-10%/-5%` HWM throttle,
    `6.5% p.a.` RBI T-Bill collateral yield)

All outputs strictly isolated under `results/banknifty/` and isolated SQLite tables
(`banknifty_backtest_results`, `banknifty_real_option_trades`).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backtest.engine import (  # noqa: E402
    COST_GRID_BPS,
    PRIMARY_COST_BPS,
    RISK_FREE_ANNUAL,
    SPREAD_RISK_BUDGET,
    SPREAD_SLIPPAGE_BPS,
    _summarize_return_series,
    simulate_long_short_v4,
    simulate_real_nse_vertical_spreads,
    simulate_strategy,
    simulate_trend_shield_v4,
)
from data.db import (  # noqa: E402
    DEFAULT_DB_PATH,
    log_banknifty_backtest,
    log_banknifty_real_option_trades,
)

BN_CHAIN_DIR = PROJECT_ROOT / "data" / "processed" / "banknifty_chain"
BN_DATASET_PATH = PROJECT_ROOT / "features" / "banknifty_dataset.parquet"
BN_RESULTS_DIR = PROJECT_ROOT / "results" / "banknifty"
BN_OOF_PATH = BN_RESULTS_DIR / "multimodal_oof_predictions.parquet"


def load_banknifty_vertical_spread_lookup(chain_dir: Path = BN_CHAIN_DIR) -> tuple[dict, dict]:
    """Load 2024-2026 solved BANKNIFTY liquid contracts and pre-index 15-35 DTE ~2% OTM spreads."""
    cols = ["date", "expiry", "dte", "strike", "opt_type", "price", "close", "spot", "forward", "liquid"]
    frames = []
    for yr in (2024, 2025, 2026):
        p = chain_dir / f"banknifty_options_{yr}.parquet"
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

    liq = chain[(chain["liquid"] == True) & (chain["dte"] >= 12) & (chain["dte"] <= 45) & (chain["px"] > 0.5)].copy()  # noqa: E712
    liq["date_str"] = liq["date"].dt.strftime("%Y-%m-%d")
    liq["exp_str"] = liq["expiry"].dt.strftime("%Y-%m-%d")
    liq["ref"] = liq["forward"].fillna(liq["spot"])

    spread_by_day: dict[tuple[str, str], dict[str, Any]] = {}
    for (d_str, ot), grp in liq.groupby(["date_str", "opt_type"]):
        primary = grp[(grp["dte"] >= 15) & (grp["dte"] <= 35)]
        use_grp = primary if not primary.empty else grp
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


def _simulate_buy_and_hold_bn(oof_df: pd.DataFrame, cost_bps: float = PRIMARY_COST_BPS) -> tuple[dict[str, Any], pd.DataFrame]:
    """Bank Nifty Buy & Hold benchmark over the exact 700 OOF days."""
    n = len(oof_df)
    fwd = oof_df["fwd_ret_1d"].to_numpy(dtype=np.float64)
    pos = np.ones(n, dtype=np.float64)
    turn = np.zeros(n, dtype=np.float64)
    turn[0] = 1.0
    cost = turn * (cost_bps / 10000.0)
    net = fwd - cost
    metrics, eq, dd = _summarize_return_series(
        mode="long_short",
        strategy="banknifty_buy_and_hold",
        buy_ce_thresh=0.52,
        buy_pe_thresh=0.48,
        cost_bps=cost_bps,
        net_ret=net,
        positions=pos,
        turnover=turn,
    )
    daily = pd.DataFrame({"date": pd.to_datetime(oof_df["date"]).values, "cum_equity": eq, "drawdown": dd, "net_ret": net})
    return metrics, daily


def run_banknifty_backtest(
    oof_path: Path = BN_OOF_PATH,
    dataset_path: Path = BN_DATASET_PATH,
    chain_dir: Path = BN_CHAIN_DIR,
    results_dir: Path = BN_RESULTS_DIR,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Run full Bank Nifty causal backtest suite & save strictly isolated outputs."""
    t0 = time.perf_counter()
    print("=== Step A2 (2/4): BANKNIFTY Institutional & Real NSE Vertical Spread Backtest ===")
    oof = pd.read_parquet(oof_path).sort_values("date", ascending=True).reset_index(drop=True)
    ds = pd.read_parquet(dataset_path).sort_values("date", ascending=True).reset_index(drop=True)
    idx = oof["row_idx"].to_numpy(dtype=np.int64)
    rv20 = ds.loc[idx, "realized_vol_20d"].to_numpy(dtype=np.float64)
    spot_px = ds.loc[idx, "close"].to_numpy(dtype=np.float64)
    vix_px = ds.loc[idx, "vix_close"].to_numpy(dtype=np.float64)

    preloaded_lookup = load_banknifty_vertical_spread_lookup(chain_dir)
    print(f"Pre-indexed BANKNIFTY vertical spreads: {len(preloaded_lookup[1]):,} day-side spreads")

    m_ts, d_ts = simulate_trend_shield_v4(oof, rv20, cost_bps=PRIMARY_COST_BPS)
    m_ls, d_ls = simulate_long_short_v4(oof, rv20, cost_bps=PRIMARY_COST_BPS)
    m_sp_flat, d_sp_flat, trades_flat = simulate_real_nse_vertical_spreads(
        d_ls,
        spot_prices=spot_px,
        vix_series=vix_px,
        risk_budget=SPREAD_RISK_BUDGET,
        vol_scaled=False,
        slippage_bps=SPREAD_SLIPPAGE_BPS,
        risk_free_annual=RISK_FREE_ANNUAL,
        preloaded_lookup=preloaded_lookup,
    )
    m_sp_vs, d_sp_vs, trades_vs = simulate_real_nse_vertical_spreads(
        d_ls,
        spot_prices=spot_px,
        vix_series=vix_px,
        risk_budget=SPREAD_RISK_BUDGET,
        vol_scaled=True,
        slippage_bps=SPREAD_SLIPPAGE_BPS,
        risk_free_annual=RISK_FREE_ANNUAL,
        preloaded_lookup=preloaded_lookup,
    )
    m_v4, d_v4 = simulate_strategy(oof, "option_edge_late_fusion_v4", buy_ce_thresh=0.52, buy_pe_thresh=0.48, cost_bps=PRIMARY_COST_BPS)
    m_prev, d_prev = simulate_strategy(oof, "prev_direction_baseline", buy_ce_thresh=0.52, buy_pe_thresh=0.48, cost_bps=PRIMARY_COST_BPS)
    m_bh, d_bh = _simulate_buy_and_hold_bn(oof, cost_bps=PRIMARY_COST_BPS)

    summary_rows = [m_ts, m_ls, m_sp_flat, m_sp_vs, m_v4, m_prev, m_bh]
    summary_df = pd.DataFrame(summary_rows)

    eq_df = pd.DataFrame(
        {
            "date": pd.to_datetime(oof["date"]).values,
            "fold": oof["fold"].to_numpy(dtype=np.int64),
            "regime_vol": oof["regime_vol"].values,
            "regime_trend": oof["regime_trend"].values,
            "eq_option_edge_trend_shield_v4": d_ts["cum_equity"].values,
            "dd_option_edge_trend_shield_v4": d_ts["drawdown"].values,
            "ret_option_edge_trend_shield_v4": d_ts["net_ret"].values,
            "eq_option_edge_long_short_v4": d_ls["cum_equity"].values,
            "dd_option_edge_long_short_v4": d_ls["drawdown"].values,
            "ret_option_edge_long_short_v4": d_ls["net_ret"].values,
            "eq_real_nse_option_spread_v4": d_sp_flat["cum_equity"].values,
            "dd_real_nse_option_spread_v4": d_sp_flat["drawdown"].values,
            "ret_real_nse_option_spread_v4": d_sp_flat["net_ret"].values,
            "eq_real_nse_option_spread_volscaled_v4": d_sp_vs["cum_equity"].values,
            "dd_real_nse_option_spread_volscaled_v4": d_sp_vs["drawdown"].values,
            "ret_real_nse_option_spread_volscaled_v4": d_sp_vs["net_ret"].values,
            "eq_option_edge_late_fusion_v4": d_v4["cum_equity"].values,
            "dd_option_edge_late_fusion_v4": d_v4["drawdown"].values,
            "eq_prev_direction_baseline": d_prev["cum_equity"].values,
            "dd_prev_direction_baseline": d_prev["drawdown"].values,
            "eq_banknifty_buy_and_hold": d_bh["cum_equity"].values,
            "dd_banknifty_buy_and_hold": d_bh["drawdown"].values,
            "ret_banknifty_buy_and_hold": d_bh["net_ret"].values,
        }
    )

    # Cost sensitivity grid [0, 2, 5, 10, 15] bps/side
    cost_rows = []
    for bps in COST_GRID_BPS:
        c_ts, _ = simulate_trend_shield_v4(oof, rv20, cost_bps=bps)
        c_ls, d_ls_c = simulate_long_short_v4(oof, rv20, cost_bps=bps)
        c_sf, _, _ = simulate_real_nse_vertical_spreads(
            d_ls_c, spot_prices=spot_px, vix_series=vix_px, vol_scaled=False, slippage_bps=bps, preloaded_lookup=preloaded_lookup
        )
        c_sv, _, _ = simulate_real_nse_vertical_spreads(
            d_ls_c, spot_prices=spot_px, vix_series=vix_px, vol_scaled=True, slippage_bps=bps, preloaded_lookup=preloaded_lookup
        )
        c_v4, _ = simulate_strategy(oof, "option_edge_late_fusion_v4", buy_ce_thresh=0.52, buy_pe_thresh=0.48, cost_bps=bps)
        c_pr, _ = simulate_strategy(oof, "prev_direction_baseline", buy_ce_thresh=0.52, buy_pe_thresh=0.48, cost_bps=bps)
        c_bh, _ = _simulate_buy_and_hold_bn(oof, cost_bps=bps)
        cost_rows.extend([c_ts, c_ls, c_sf, c_sv, c_v4, c_pr, c_bh])
    cost_df = pd.DataFrame(cost_rows)

    results_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(results_dir / "backtest_summary.csv", index=False)
    eq_df.to_parquet(results_dir / "backtest_equity_curves.parquet", index=False)
    cost_df.to_csv(results_dir / "backtest_cost_sensitivity.csv", index=False)
    trades_flat.to_csv(results_dir / "real_option_trades.csv", index=False)
    trades_vs.to_csv(results_dir / "real_option_trades_volscaled.csv", index=False)

    n_bt = log_banknifty_backtest(summary_rows=summary_rows, db_path=db_path)
    n_tf = log_banknifty_real_option_trades(run_tag="banknifty_flat_v4", trade_rows=trades_flat.to_dict("records"), db_path=db_path)
    n_tv = log_banknifty_real_option_trades(run_tag="banknifty_volscaled_v4", trade_rows=trades_vs.to_dict("records"), db_path=db_path)

    print(f"Completed BANKNIFTY backtest in {time.perf_counter() - t0:.1f}s | SQLite logged: summary={n_bt}, flat={n_tf}, volscaled={n_tv}")
    print("\n--- BANKNIFTY OOF Backtest Summary (700 Days: 2024-01-16 -> 2026-11-25) ---")
    print(
        summary_df[
            [
                "strategy",
                "cost_bps",
                "total_return_pct",
                "annualized_return_pct",
                "sharpe_ratio",
                "sortino_ratio",
                "max_drawdown_pct",
                "calmar_ratio",
                "profit_factor",
                "n_trades",
            ]
        ].to_string(index=False)
    )
    return {"summary": summary_df, "equity": eq_df, "trades_flat": trades_flat, "trades_vs": trades_vs}


if __name__ == "__main__":
    run_banknifty_backtest()
