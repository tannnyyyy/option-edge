"""Phase 7 Formal Statistical Significance Test Suite for OptionEdge.

Executes paired, autocorrelation-aware statistical tests strictly on all 700 OOF
test days (2024-01-16 -> 2026-11-25):
    1. Exact McNemar's Test (scipy.stats.binomtest on discordant pairs):
       - trend_fusion_v3 vs persistence_baseline
       - trend_fusion_v3 vs majority_baseline
       - hybrid_fusion_v2 vs vit_only
       - option_edge_late_fusion_v4 vs hybrid_fusion_v3
    2. Paired Diebold-Mariano (DM) Calibration Test (Brier loss differential, Newey-West lag=1):
       - option_edge_late_fusion_v4 vs hybrid_fusion_v3
       - trend_fusion_v3 vs persistence_baseline
    3. Circular Block-Bootstrap Test (5,000 resamples, block_len=5, seed=42):
       - real_nse_option_spread_v4 vs nifty_buy_and_hold (Ann. Return & Sharpe diff)
       - real_nse_option_spread_volscaled_v4 vs nifty_buy_and_hold (Ann. Return, Sharpe, Calmar diff)
       - option_edge_trend_shield_v4 vs nifty_buy_and_hold (Max Drawdown reduction)

Saves `results/statistical_tests.csv` and logs to SQLite `phase7_stat_tests`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.db import DEFAULT_DB_PATH, log_phase7_stat_tests  # noqa: E402

OOF_PATH = PROJECT_ROOT / "results" / "multimodal_oof_predictions.parquet"
EQ_PATH = PROJECT_ROOT / "results" / "backtest_equity_curves.parquet"
RESULTS_DIR = PROJECT_ROOT / "results"

BOOT_RESAMPLES = 5000
BLOCK_LEN = 5
SEED = 42


def _sig_badge(p_value: float) -> str:
    if p_value < 0.001:
        return "*** p<0.001"
    if p_value < 0.01:
        return "** p<0.01"
    if p_value < 0.05:
        return "* p<0.05"
    return "ns"


def exact_mcnemar_test(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    comparison: str,
) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary predictions (Model A vs Model B)."""
    yt = np.asarray(y_true, dtype=np.int64)
    ca = ((np.asarray(prob_a, dtype=np.float64) >= 0.5).astype(np.int64) == yt)
    cb = ((np.asarray(prob_b, dtype=np.float64) >= 0.5).astype(np.int64) == yt)

    # Discordant counts: n_10 = A right & B wrong; n_01 = A wrong & B right
    n_10 = int(np.sum(ca & (~cb)))
    n_01 = int(np.sum((~ca) & cb))
    n_disc = n_10 + n_01
    n = len(yt)

    acc_diff = float(ca.mean() - cb.mean())  # positive => A more accurate than B
    # Paired standard error for accuracy difference (exact paired Wald CI)
    d = ca.astype(np.float64) - cb.astype(np.float64)
    se = float(np.std(d, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    ci_lo = acc_diff - 1.96 * se
    ci_hi = acc_diff + 1.96 * se

    if n_disc > 0:
        chi2_cc = float(((abs(n_10 - n_01) - 1.0) ** 2) / n_disc) if abs(n_10 - n_01) >= 1 else 0.0
        p_val = float(stats.binomtest(n_10, n_disc, 0.5, alternative="two-sided").pvalue)
    else:
        chi2_cc = 0.0
        p_val = 1.0

    badge = _sig_badge(p_val)
    direction = "outperforms" if acc_diff > 0 else "underperforms"
    interp = (
        f"Discordant pairs (A-right/B-wrong={n_10}, B-right/A-wrong={n_01}); "
        f"A {direction} B by {acc_diff*100:+.2f} pp ({badge})."
    )
    return {
        "test_name": "Exact McNemar",
        "comparison": comparison,
        "metric": "Accuracy Diff (A - B)",
        "stat_value": round(chi2_cc, 4),
        "diff_value": round(acc_diff, 4),
        "ci_95_low": round(ci_lo, 4),
        "ci_95_high": round(ci_hi, 4),
        "p_value": float(p_val),
        "significance_badge": badge,
        "interpretation": interp,
    }


def diebold_mariano_brier_test(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    comparison: str,
    lag: int = 1,
) -> dict[str, Any]:
    """Paired Diebold-Mariano test on Brier loss differential with Newey-West HAC (lag=1).

    Defines loss differential d_t = (p_B - y)^2 - (p_A - y)^2 so positive diff_value
    means Model A has strictly lower (better) Brier score than Model B.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    pa = np.clip(np.asarray(prob_a, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    pb = np.clip(np.asarray(prob_b, dtype=np.float64), 1e-7, 1.0 - 1e-7)

    loss_a = (pa - yt) ** 2
    loss_b = (pb - yt) ** 2
    d = loss_b - loss_a  # positive => A has lower Brier loss (better calibration)
    n = len(d)
    d_mean = float(np.mean(d))
    d_centered = d - d_mean

    # Newey-West HAC long-run variance estimator with Bartlett kernel (lag=1)
    gamma0 = float(np.dot(d_centered, d_centered) / n)
    var_nw = gamma0
    for k in range(1, lag + 1):
        w = 1.0 - k / (lag + 1.0)
        gammak = float(np.dot(d_centered[k:], d_centered[:-k]) / n)
        var_nw += 2.0 * w * gammak

    se = float(np.sqrt(max(var_nw, 1e-18) / n))
    dm_stat = float(d_mean / se) if se > 0 else 0.0
    p_val = float(2.0 * stats.norm.sf(abs(dm_stat)))
    ci_lo = d_mean - 1.96 * se
    ci_hi = d_mean + 1.96 * se
    badge = _sig_badge(p_val)

    interp = (
        f"Brier reduction (B - A) = {d_mean:+.4f} (DM={dm_stat:+.2f}, NW lag={lag}); "
        f"Model A calibration {'significantly better' if (p_val < 0.05 and d_mean > 0) else 'difference ' + badge}."
    )
    return {
        "test_name": "Diebold-Mariano (NW lag=1)",
        "comparison": comparison,
        "metric": "Brier Improvement (B - A)",
        "stat_value": round(dm_stat, 4),
        "diff_value": round(d_mean, 4),
        "ci_95_low": round(ci_lo, 4),
        "ci_95_high": round(ci_hi, 4),
        "p_value": float(p_val),
        "significance_badge": badge,
        "interpretation": interp,
    }


def _ann_return(r: np.ndarray) -> float:
    eq = float(np.prod(1.0 + r))
    return float((eq ** (252.0 / len(r)) - 1.0) * 100.0) if eq > 0 else -100.0


def _sharpe(r: np.ndarray) -> float:
    sd = float(np.std(r, ddof=1))
    return float((np.mean(r) / sd) * np.sqrt(252.0)) if sd > 1e-12 else 0.0


def _max_dd_abs(r: np.ndarray) -> float:
    eq = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.maximum(eq, 1.0))
    dd = eq / peak - 1.0
    return float(abs(np.min(dd)) * 100.0)


def _calmar(r: np.ndarray) -> float:
    mdd = _max_dd_abs(r)
    return float(_ann_return(r) / mdd) if mdd > 1e-9 else 0.0


def circular_block_bootstrap_test(
    ret_a: np.ndarray,
    ret_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    comparison: str,
    metric_name: str,
    *,
    n_boot: int = BOOT_RESAMPLES,
    block_len: int = BLOCK_LEN,
    seed: int = SEED,
) -> dict[str, Any]:
    """Paired circular block-bootstrap preserving serial & cross-strategy dependence."""
    ra = np.asarray(ret_a, dtype=np.float64)
    rb = np.asarray(ret_b, dtype=np.float64)
    n = len(ra)
    obs_diff = float(metric_fn(ra, rb))

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_len))
    offsets = np.arange(block_len, dtype=np.int64)

    boot_diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).reshape(-1)[:n] % n
        boot_diffs[b] = metric_fn(ra[idx], rb[idx])

    ci_lo = float(np.percentile(boot_diffs, 2.5))
    ci_hi = float(np.percentile(boot_diffs, 97.5))
    boot_se = float(np.std(boot_diffs, ddof=1))
    z_stat = float(obs_diff / boot_se) if boot_se > 1e-12 else 0.0

    # Two-sided bootstrap p-value testing H0: true difference == 0
    p_left = float(np.mean(boot_diffs <= 0.0))
    p_right = float(np.mean(boot_diffs >= 0.0))
    p_val = float(min(1.0, 2.0 * min(p_left, p_right)))
    # Guard against exact 0.0 with finite bootstrap precision (1 / (n_boot + 1))
    p_val = max(p_val, 1.0 / (n_boot + 1.0))

    badge = _sig_badge(p_val)
    interp = (
        f"Observed diff = {obs_diff:+.3f}, 95% block-bootstrap CI [{ci_lo:+.3f}, {ci_hi:+.3f}] "
        f"({n_boot} resamples, block={block_len}; {badge})."
    )
    return {
        "test_name": f"Circular Block-Bootstrap (B={n_boot}, L={block_len})",
        "comparison": comparison,
        "metric": metric_name,
        "stat_value": round(z_stat, 4),
        "diff_value": round(obs_diff, 4),
        "ci_95_low": round(ci_lo, 4),
        "ci_95_high": round(ci_hi, 4),
        "p_value": float(p_val),
        "significance_badge": badge,
        "interpretation": interp,
    }


def run_stat_tests(
    oof_path: Path = OOF_PATH,
    eq_path: Path = EQ_PATH,
    results_dir: Path = RESULTS_DIR,
    db_path: Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Execute full Phase 7 statistical significance suite on 700 OOF days."""
    oof = pd.read_parquet(oof_path).sort_values("date", ascending=True).reset_index(drop=True)
    eq = pd.read_parquet(eq_path).sort_values("date", ascending=True).reset_index(drop=True)
    assert len(oof) == len(eq) == 700

    y_1d = oof["target_1d"].to_numpy(dtype=np.int64)
    y_tr = oof["target_trend_next"].to_numpy(dtype=np.int64)
    p_pers = oof["prev_trend_state"].to_numpy(dtype=np.float64)
    p_maj_tr = np.ones(len(y_tr), dtype=np.float64)  # majority trend class = 1 (Bull) in all folds

    rows: list[dict[str, Any]] = []

    # 1-4: Exact McNemar's Tests
    rows.append(
        exact_mcnemar_test(y_tr, oof["prob_trend_v3"], p_pers, "trend_fusion_v3 vs persistence_baseline")
    )
    rows.append(
        exact_mcnemar_test(y_tr, oof["prob_trend_v3"], p_maj_tr, "trend_fusion_v3 vs majority_baseline")
    )
    rows.append(
        exact_mcnemar_test(y_1d, oof["prob_hybrid_fusion_v2"], oof["prob_vit_only"], "hybrid_fusion_v2 vs vit_only")
    )
    rows.append(
        exact_mcnemar_test(
            y_1d,
            oof["prob_option_edge_late_fusion_v4"],
            oof["prob_hybrid_fusion_v3"],
            "option_edge_late_fusion_v4 vs hybrid_fusion_v3",
        )
    )

    # 5-6: Paired Diebold-Mariano Calibration Tests (Brier loss differential, NW lag=1)
    rows.append(
        diebold_mariano_brier_test(
            y_1d,
            oof["prob_option_edge_late_fusion_v4"],
            oof["prob_hybrid_fusion_v3"],
            "option_edge_late_fusion_v4 vs hybrid_fusion_v3",
            lag=1,
        )
    )
    rows.append(
        diebold_mariano_brier_test(
            y_tr,
            oof["prob_trend_v3"],
            p_pers,
            "trend_fusion_v3 vs persistence_baseline",
            lag=1,
        )
    )

    # 7-9: Circular Block-Bootstrap Tests on paired daily OOF net returns
    r_bh = eq["ret_nifty_buy_and_hold"].to_numpy(dtype=np.float64)
    r_sp = eq["ret_real_nse_option_spread_v4"].to_numpy(dtype=np.float64)
    r_spv = eq["ret_real_nse_option_spread_volscaled_v4"].to_numpy(dtype=np.float64)
    r_ts = eq["ret_option_edge_trend_shield_v4"].to_numpy(dtype=np.float64)

    # 7. Flat 10% real NSE spreads vs NIFTY Buy & Hold
    rows.append(
        circular_block_bootstrap_test(
            r_sp,
            r_bh,
            lambda a, b: _ann_return(a) - _ann_return(b),
            "real_nse_option_spread_v4 vs nifty_buy_and_hold",
            "Ann. Return Diff (%)",
        )
    )
    rows.append(
        circular_block_bootstrap_test(
            r_sp,
            r_bh,
            lambda a, b: _sharpe(a) - _sharpe(b),
            "real_nse_option_spread_v4 vs nifty_buy_and_hold",
            "Sharpe Ratio Diff",
        )
    )

    # 8. Vol-Scaled + DD-Throttled real NSE spreads vs NIFTY Buy & Hold
    rows.append(
        circular_block_bootstrap_test(
            r_spv,
            r_bh,
            lambda a, b: _ann_return(a) - _ann_return(b),
            "real_nse_option_spread_volscaled_v4 vs nifty_buy_and_hold",
            "Ann. Return Diff (%)",
        )
    )
    rows.append(
        circular_block_bootstrap_test(
            r_spv,
            r_bh,
            lambda a, b: _sharpe(a) - _sharpe(b),
            "real_nse_option_spread_volscaled_v4 vs nifty_buy_and_hold",
            "Sharpe Ratio Diff",
        )
    )
    rows.append(
        circular_block_bootstrap_test(
            r_spv,
            r_bh,
            lambda a, b: _calmar(a) - _calmar(b),
            "real_nse_option_spread_volscaled_v4 vs nifty_buy_and_hold",
            "Calmar Ratio Diff",
        )
    )

    # 9. Trend Shield vs NIFTY Buy & Hold (Max Drawdown reduction: |DD_BH| - |DD_TS| > 0 means lower DD)
    rows.append(
        circular_block_bootstrap_test(
            r_ts,
            r_bh,
            lambda a, b: _max_dd_abs(b) - _max_dd_abs(a),
            "option_edge_trend_shield_v4 vs nifty_buy_and_hold",
            "Max Drawdown Reduction (pp)",
        )
    )

    stat_df = pd.DataFrame(rows)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_csv = results_dir / "statistical_tests.csv"
    stat_df.to_csv(out_csv, index=False)

    n_logged = log_phase7_stat_tests(test_rows=rows, db_path=db_path)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 260)
    print("=== OptionEdge Phase 7: Formal Statistical Significance Suite Complete ===")
    print(f"Saved CSV          : {out_csv} ({len(stat_df)} tests)")
    print(f"SQLite logged rows : phase7_stat_tests={n_logged}")
    print("\n--- results/statistical_tests.csv ---")
    print(
        stat_df[
            [
                "test_name",
                "comparison",
                "metric",
                "stat_value",
                "diff_value",
                "ci_95_low",
                "ci_95_high",
                "p_value",
                "significance_badge",
            ]
        ].to_string(index=False)
    )
    return stat_df


if __name__ == "__main__":
    run_stat_tests()
