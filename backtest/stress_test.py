"""Sprint B (Deliverable 2): Parameter Stability Plateau & Named Crash-Window Audit.

1. Parameter Stability Plateau (`results/stress_test_grid.csv`):
   Re-simulates `real_nse_option_spread_volscaled_v4` over the exact 70 NIFTY 50 and
   72 BANKNIFTY OOF spread signals across:
     - Base sleeve size: [0.04, 0.05, 0.06, 0.07, 0.08]
       (causal VIX-scaled sleeve = clip(base * (14/VIX), 0.5*base, 1.25*base) + -10%/-5% HWM throttle)
     - Extreme one-way spread slippage: [15, 25, 35] bps/side
   Proves performance rests on a broad, stable plateau rather than a cherry-picked point.

2. Named Historical Indian Market Crash-Window Audit (`results/crash_window_audit.csv`):
   Slices daily OOF equity curves across 3 real 2024-2026 Indian market regimes:
     1) June 2024 Election Volatility Shock  (2024-05-27 -> 2024-06-14)
     2) Oct 2024 - Feb 2025 FII Correction   (2024-09-27 -> 2025-03-04)
     3) 2025-2026 Recovery & Consolidation   (2025-03-05 -> 2026-11-25)
   Compares Window Return (%), Window Max DD (%), and Annualized Vol (%) for Buy & Hold,
   Trend-Shield v4, Flat 10% Real Spreads, and Vol-Scaled Real Spreads across BOTH indices.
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

from backtest.banknifty_engine import load_banknifty_vertical_spread_lookup  # noqa: E402
from backtest.engine import (  # noqa: E402
    RISK_FREE_ANNUAL,
    _load_nse_vertical_spread_lookup,
    _summarize_return_series,
    simulate_long_short_v4,
)

BASE_SLEEVE_GRID = [0.04, 0.05, 0.06, 0.07, 0.08]
SLIPPAGE_GRID_BPS = [15.0, 25.0, 35.0]

CRASH_WINDOWS = [
    ("June 2024 Election Volatility Shock", "2024-05-27", "2024-06-14"),
    ("Oct 2024 – Feb 2025 FII Correction", "2024-09-27", "2025-03-04"),
    ("2025–2026 Recovery & Consolidation", "2025-03-05", "2026-11-25"),
]

STRESS_GRID_OUT = PROJECT_ROOT / "results" / "stress_test_grid.csv"
CRASH_AUDIT_OUT = PROJECT_ROOT / "results" / "crash_window_audit.csv"


def _simulate_volscaled_parametrized(
    ls_daily: pd.DataFrame,
    *,
    spot_prices: np.ndarray,
    vix_series: np.ndarray,
    base_sleeve: float,
    slippage_bps: float,
    preloaded_lookup: tuple[dict, dict],
    risk_free_annual: float = RISK_FREE_ANNUAL,
) -> dict[str, Any]:
    """Parametrized causal vol-scaled + HWM-throttled vertical spread simulation.

    At `base_sleeve = 0.06` (`min=0.03`, `max=0.075`) and `slippage_bps = 15.0`,
    reproduces `real_nse_option_spread_volscaled_v4` bit-for-bit.
    """
    contract_px, spread_by_day = preloaded_lookup
    dates = ls_daily["trade_date"].tolist()
    states = ls_daily["state"].to_numpy(dtype=np.int64)
    n_days = len(dates)

    min_sleeve = 0.5 * base_sleeve
    max_sleeve = 1.25 * base_sleeve
    slip = slippage_bps / 10000.0
    rf_daily = risk_free_annual / 252.0

    cash = 1.0
    hwm = 1.0
    throttled = False
    held: dict[str, Any] | None = None
    daily_net_ret = np.zeros(n_days, dtype=np.float64)
    daily_pos = np.zeros(n_days, dtype=np.float64)
    daily_turnover = np.zeros(n_days, dtype=np.float64)
    trade_port_rets: list[float] = []
    n_ce, n_pe = 0, 0
    prev_equity = 1.0

    for i in range(n_days):
        dt = dates[i]
        desired_state = int(states[i])
        day_turn = 0.0

        cash *= 1.0 + rf_daily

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

            exit_reason = None
            if i == n_days - 1:
                exit_reason = "end_of_oos"
            elif desired_state != held["dir"]:
                exit_reason = "signal_exit"
            elif cur_dte <= 4:
                exit_reason = "dte_roll"

            if exit_reason is not None:
                exit_val = max(0.0, cur_val * (1.0 - slip))
                spread_ret = max(-1.0, (exit_val / held["entry_debit"]) - 1.0)
                proceeds = held["notional"] * (1.0 + spread_ret)
                trade_port_rets.append((proceeds - held["notional"]) / held["entry_equity"])
                cash += proceeds
                day_turn += held["sleeve_weight"]
                if held["opt_type"] == "CE":
                    n_ce += 1
                else:
                    n_pe += 1
                held = None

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

        if held is None and desired_state != 0 and i < n_days - 1:
            opt_type = "CE" if desired_state == 1 else "PE"
            sp = spread_by_day.get((dt, opt_type))
            if sp is not None:
                vix_t = max(float(vix_series[i]), 5.0)
                dyn_sleeve = float(np.clip(base_sleeve * (14.0 / vix_t), min_sleeve, max_sleeve))
                sleeve_t = 0.5 * dyn_sleeve if throttled else dyn_sleeve
                entry_debit = sp["net_debit"] * (1.0 + slip)
                notional = cash * sleeve_t
                cash -= notional
                day_turn += sleeve_t
                held = {
                    "dir": desired_state,
                    "opt_type": opt_type,
                    "expiry": sp["expiry"],
                    "last_dte": sp["dte"],
                    "long_strike": sp["long_strike"],
                    "short_strike": sp["short_strike"],
                    "width": sp["width"],
                    "entry_debit": entry_debit,
                    "last_val": sp["net_debit"],
                    "sleeve_weight": sleeve_t,
                    "notional": notional,
                    "entry_equity": cash + notional,
                }

        if held is not None:
            mtm_ret = max(-1.0, (held["last_val"] / held["entry_debit"]) - 1.0)
            mtm_val = held["notional"] * (1.0 + mtm_ret)
            daily_pos[i] = held["dir"] * held["sleeve_weight"]
        else:
            mtm_val = 0.0
            daily_pos[i] = 0.0

        cur_equity = cash + mtm_val
        hwm = max(hwm, cur_equity)
        daily_net_ret[i] = (cur_equity / prev_equity) - 1.0
        daily_turnover[i] = day_turn
        prev_equity = cur_equity

    metrics, _, _ = _summarize_return_series(
        mode="stress_plateau",
        strategy="real_nse_option_spread_volscaled_v4",
        buy_ce_thresh=0.55,
        buy_pe_thresh=0.30,
        cost_bps=slippage_bps,
        net_ret=daily_net_ret,
        positions=daily_pos,
        turnover=daily_turnover,
        active_trade_returns=np.asarray(trade_port_rets, dtype=np.float64),
        n_trades_override=len(trade_port_rets),
        n_ce_override=n_ce,
        n_pe_override=n_pe,
    )
    return metrics


def run_parameter_stress_grid() -> pd.DataFrame:
    """Run 2 indices x 5 base sleeves x 3 slippage tiers = 30-row parameter stability plateau."""
    specs = [
        (
            "NIFTY 50",
            PROJECT_ROOT / "results" / "multimodal_oof_predictions.parquet",
            PROJECT_ROOT / "features" / "dataset.parquet",
            _load_nse_vertical_spread_lookup,
        ),
        (
            "BANKNIFTY",
            PROJECT_ROOT / "results" / "banknifty" / "multimodal_oof_predictions.parquet",
            PROJECT_ROOT / "features" / "banknifty_dataset.parquet",
            load_banknifty_vertical_spread_lookup,
        ),
    ]

    rows: list[dict[str, Any]] = []
    for idx_name, oof_p, ds_p, loader_fn in specs:
        oof = pd.read_parquet(oof_p).sort_values("date").reset_index(drop=True)
        ds = pd.read_parquet(ds_p).sort_values("date").reset_index(drop=True)
        r_idx = oof["row_idx"].to_numpy(dtype=np.int64)
        rv20 = ds.loc[r_idx, "realized_vol_20d"].to_numpy(dtype=np.float64)
        spot = ds.loc[r_idx, "close"].to_numpy(dtype=np.float64)
        vix = ds.loc[r_idx, "vix_close"].to_numpy(dtype=np.float64)

        _, ls_daily = simulate_long_short_v4(oof, rv20, cost_bps=5.0)
        lookup = loader_fn()

        for b_sl in BASE_SLEEVE_GRID:
            for slip_bps in SLIPPAGE_GRID_BPS:
                m = _simulate_volscaled_parametrized(
                    ls_daily,
                    spot_prices=spot,
                    vix_series=vix,
                    base_sleeve=b_sl,
                    slippage_bps=slip_bps,
                    preloaded_lookup=lookup,
                )
                rows.append(
                    {
                        "index": idx_name,
                        "base_sleeve": round(b_sl, 3),
                        "slippage_bps": float(slip_bps),
                        "total_return_pct": float(m["total_return_pct"]),
                        "annualized_return_pct": float(m["annualized_return_pct"]),
                        "sharpe_ratio": float(m["sharpe_ratio"]),
                        "max_drawdown_pct": float(m["max_drawdown_pct"]),
                        "calmar_ratio": float(m["calmar_ratio"]),
                        "total_turnover": float(m["total_turnover"]),
                        "n_trades": int(m["n_trades"]),
                    }
                )

    grid_df = pd.DataFrame(rows)
    STRESS_GRID_OUT.parent.mkdir(parents=True, exist_ok=True)
    grid_df.to_csv(STRESS_GRID_OUT, index=False)
    return grid_df


def run_crash_window_audit() -> pd.DataFrame:
    """Slice exact OOF equity curves across 3 named 2024-2026 Indian market windows."""
    index_configs = [
        (
            "NIFTY 50",
            PROJECT_ROOT / "results" / "backtest_equity_curves.parquet",
            [
                ("buy_and_hold", "ret_nifty_buy_and_hold"),
                ("option_edge_trend_shield_v4", "ret_option_edge_trend_shield_v4"),
                ("real_nse_option_spread_v4", "ret_real_nse_option_spread_v4"),
                ("real_nse_option_spread_volscaled_v4", "ret_real_nse_option_spread_volscaled_v4"),
            ],
        ),
        (
            "BANKNIFTY",
            PROJECT_ROOT / "results" / "banknifty" / "backtest_equity_curves.parquet",
            [
                ("buy_and_hold", "ret_banknifty_buy_and_hold"),
                ("option_edge_trend_shield_v4", "ret_option_edge_trend_shield_v4"),
                ("real_nse_option_spread_v4", "ret_real_nse_option_spread_v4"),
                ("real_nse_option_spread_volscaled_v4", "ret_real_nse_option_spread_volscaled_v4"),
            ],
        ),
    ]

    rows: list[dict[str, Any]] = []
    for idx_name, eq_path, strat_cols in index_configs:
        eq = pd.read_parquet(eq_path).sort_values("date").reset_index(drop=True)
        eq["date"] = pd.to_datetime(eq["date"]).dt.normalize()

        for win_name, dt_start, dt_end in CRASH_WINDOWS:
            sub = eq[(eq["date"] >= pd.Timestamp(dt_start)) & (eq["date"] <= pd.Timestamp(dt_end))]
            n_days = int(len(sub))
            assert n_days > 0, f"No rows in {win_name} for {idx_name}"

            for strat_label, ret_col in strat_cols:
                r = sub[ret_col].to_numpy(dtype=np.float64)
                curve = np.cumprod(1.0 + r)
                peak = np.maximum.accumulate(np.maximum(curve, 1.0))
                dd = curve / peak - 1.0
                win_ret = float((curve[-1] - 1.0) * 100.0)
                win_mdd = float(np.min(dd) * 100.0)
                win_vol = float(np.std(r, ddof=1) * np.sqrt(252.0) * 100.0) if n_days > 1 else 0.0
                rows.append(
                    {
                        "index": idx_name,
                        "window": win_name,
                        "start_date": dt_start,
                        "end_date": dt_end,
                        "n_sessions": n_days,
                        "strategy": strat_label,
                        "window_return_pct": round(win_ret, 2),
                        "window_max_dd_pct": round(win_mdd, 2),
                        "window_ann_vol_pct": round(win_vol, 2),
                    }
                )

    crash_df = pd.DataFrame(rows)
    crash_df.to_csv(CRASH_AUDIT_OUT, index=False)
    return crash_df


def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    t0 = time.perf_counter()
    print("=== Sprint B (2/4): Running Parameter Stability Plateau & Named Crash-Window Audit ===")
    grid_df = run_parameter_stress_grid()
    crash_df = run_crash_window_audit()
    print(f"Completed in {time.perf_counter() - t0:.1f}s")
    print(f"Saved stress grid  : {STRESS_GRID_OUT} ({len(grid_df)} rows)")
    print(f"Saved crash audit  : {CRASH_AUDIT_OUT} ({len(crash_df)} rows)\n")

    print("--- Parameter Stability Plateau (NIFTY 50 & BANKNIFTY) ---")
    print(grid_df.to_string(index=False))
    print("\n--- Named Crash-Window Audit (2024–2026 OOF) ---")
    print(crash_df.to_string(index=False))
    return grid_df, crash_df


if __name__ == "__main__":
    run()
