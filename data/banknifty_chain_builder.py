"""Step A1 (Part 1): Bank Nifty Black-76 Forward, IV & Greeks Solver + Validation Suite.

Root Cause of Original 0.0% Liquidity Bug in Upstream `virain/chain.py`:
    Line 107 of `virain/chain.py` hardcoded `px_spot = spot_mod.load("NIFTY").set_index("date")["close"]`
    even when `symbol="BANKNIFTY"`. Joining NIFTY 50 spot (~23,700) onto BANKNIFTY strikes (~51,400)
    caused `|K/S - 1| > 0.10` and `F/S ~ 2.16` outside `[0.90, 1.10]`, making `_fit_parity()` fail
    on 100% of BANKNIFTY expiries -> `fwd_source != "parity"` -> `liquid = 0.0%` and spot Greeks
    (`delta_s`, `gamma_s`) distorted by `F/S` (~2.16x) and `(F/S)^2` (~4.7x).

Fix & Strict Isolation:
    - Downloads `^NSEBANK` daily OHLCV (2021-10-01 -> 2026-12-03) to
      `data/processed/banknifty_spot_daily.parquet`.
    - Reads cached normalized NSE F&O bhavcopy files (`data/fo/2021..2026/fo_*.parquet`)
      strictly from local disk (`D:\\Vishwakarma\\TY\\EDI\\nifty-options-greeks-main\\...`).
    - Reuses `virain`'s exact put-call parity forward recovery (`r = 0.065`), vectorized
      64-step Black-76 bisection IV solver, full Greeks, and `liquid`/`otm` definitions,
      joining true `^NSEBANK` spot close.
    - Writes solved yearly parquets to `data/processed/banknifty_chain/banknifty_options_YYYY.parquet`
      and saves independent validation report to `results/banknifty/data_validation_report.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIRAIN_ROOT = Path(r"D:\Vishwakarma\TY\EDI\nifty-options-greeks-main\nifty-options-greeks-main")

for p in (str(PROJECT_ROOT), str(VIRAIN_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from virain import bhavcopy, black76, rates as rates_mod  # noqa: E402
from virain.chain import (  # noqa: E402
    _MIN_PAIRS,
    _MONEY_BAND,
    _fit_parity,
    _forward_for,
    _futures_curve,
)
from virain.config import DAYS_PER_YEAR, DEFAULT_RATE  # noqa: E402
from virain.validate import atm_iv_term  # noqa: E402

SPOT_DIR = VIRAIN_ROOT / "data" / "spot"
BN_SPOT_OUT = PROJECT_ROOT / "data" / "processed" / "banknifty_spot_daily.parquet"
BN_CHAIN_OUT_DIR = PROJECT_ROOT / "data" / "processed" / "banknifty_chain"
VALIDATION_OUT = PROJECT_ROOT / "results" / "banknifty" / "data_validation_report.json"

DOWNLOAD_START = "2021-10-01"
DOWNLOAD_END = "2026-12-04"  # inclusive through 2026-12-03


def fetch_banknifty_spot(out_path: Path = BN_SPOT_OUT) -> pd.DataFrame:
    """Download ^NSEBANK daily OHLCV (2021-10-01 -> 2026-12-03) and cache cleanly."""
    raw = yf.download("^NSEBANK", start=DOWNLOAD_START, end=DOWNLOAD_END, auto_adjust=False, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned empty data for ^NSEBANK")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw.rename(columns=str.lower).reset_index()
    date_col = "date" if "date" in df.columns else ("Date" if "Date" in df.columns else df.columns[0])
    df = df.rename(columns={date_col: "date"})
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    cols = [c for c in ("date", "open", "high", "low", "close", "volume") if c in df.columns]
    df = (
        df[cols]
        .dropna(subset=["open", "high", "low", "close"])
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df


def build_banknifty_chains(
    *,
    rate_default: float = DEFAULT_RATE,
    out_dir: Path = BN_CHAIN_OUT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Rebuild 2021-2026 BANKNIFTY chains with true ^NSEBANK spot join + Black-76 solver."""
    t0 = time.perf_counter()
    print("=== Step A1 (1/4): Rebuilding BANKNIFTY Black-76 Option Chains ===")
    bn_spot = fetch_banknifty_spot()
    print(
        f"Loaded ^NSEBANK spot OHLCV: {len(bn_spot):,} rows "
        f"[{bn_spot['date'].min().strftime('%Y-%m-%d')} -> {bn_spot['date'].max().strftime('%Y-%m-%d')}]"
    )

    fo = bhavcopy.load(symbol="BANKNIFTY")
    fo["date"] = pd.to_datetime(fo["date"]).dt.normalize()
    fo["expiry"] = pd.to_datetime(fo["expiry"]).dt.normalize()
    print(
        f"Loaded cached BANKNIFTY F&O bhavcopy: {len(fo):,} rows across "
        f"{fo['date'].nunique():,} sessions"
    )

    px_spot = bn_spot.set_index("date")["close"]
    opts = fo[fo["opt_type"].isin(["CE", "PE"])].copy()
    futs = fo[fo["opt_type"] == "FUT"].copy()

    traded = opts["contracts"].fillna(0) > 0
    opts["price"] = np.where(traded, opts["close"], opts["settle"])
    opts["price_source"] = np.where(traded, "close", "settle")

    opts["T"] = (opts["expiry"] - opts["date"]).dt.days / DAYS_PER_YEAR
    opts["dte"] = (opts["expiry"] - opts["date"]).dt.days
    opts = opts[opts["T"] > 0].copy()

    # Fixed spot join: map true ^NSEBANK daily close, fallback to bhavcopy underlying print
    opts["spot"] = opts["date"].map(px_spot)
    opts["spot"] = opts["spot"].fillna(opts["underlying"])
    # Secondary safety fallback: if any single trading day missed Yahoo & legacy underlying, use near future
    if opts["spot"].isna().any():
        near_fut = (
            futs[futs["contracts"].fillna(0) > 0]
            .sort_values(["date", "expiry"])
            .groupby("date")["close"]
            .first()
        )
        opts["spot"] = opts["spot"].fillna(opts["date"].map(near_fut))
    opts = opts[opts["spot"].notna() & (opts["spot"] > 0)].copy()

    uniq_dates = pd.Series(sorted(opts["date"].unique()))
    rate_by_date = dict(zip(uniq_dates, rates_mod.load(uniq_dates, rate_default)))

    fwd_rows: list[tuple[Any, ...]] = []
    fut_by_day = {d: g for d, g in futs.groupby("date")}
    days = list(opts.groupby("date", sort=True))
    for i, (d, day) in enumerate(days):
        spot_px = float(day["spot"].iloc[0])
        fut_pts = _futures_curve(fut_by_day.get(d, futs.iloc[:0]), spot_px, d)
        for expiry, grp in day.groupby("expiry"):
            T_val = float(grp["T"].iloc[0])
            liq = grp[(grp["contracts"].fillna(0) > 0) & (grp["price"] > 0)]
            wide = liq[(liq["strike"] / spot_px - 1.0).abs() <= _MONEY_BAND]
            ce = wide[wide["opt_type"] == "CE"].set_index("strike")["price"]
            pe = wide[wide["opt_type"] == "PE"].set_index("strike")["price"]
            common = ce.index.intersection(pe.index)
            r_d = float(rate_by_date.get(d, rate_default))
            fit = None
            if len(common) >= _MIN_PAIRS:
                fit = _fit_parity(
                    common.values.astype(float),
                    ce.loc[common].values.astype(float),
                    pe.loc[common].values.astype(float),
                    T_val,
                    r_d,
                    spot_px,
                )
            if fit is None:
                fit = _forward_for(expiry, T_val, spot_px, fut_pts, r_d)
            fwd_rows.append((d, expiry, fit.fwd, fit.rate, fit.source, fit.n_pairs, fit.disp_bp))
        if i % 250 == 0:
            print(f"  Parity forwards solved: {i}/{len(days)} sessions", flush=True)

    fwd = pd.DataFrame(
        fwd_rows,
        columns=["date", "expiry", "forward", "r", "fwd_source", "n_pairs", "fwd_disp_bp"],
    )
    df = opts.merge(fwd, on=["date", "expiry"], how="left")
    df = df[df["price"].notna() & (df["price"] > 0)].copy()

    is_call = (df["opt_type"] == "CE").to_numpy()
    F = df["forward"].to_numpy(dtype=float)
    K = df["strike"].to_numpy(dtype=float)
    T = df["T"].to_numpy(dtype=float)
    r = df["r"].to_numpy(dtype=float)
    P = df["price"].to_numpy(dtype=float)

    print(f"  Solving Black-76 implied vol & Greeks for {len(df):,} BANKNIFTY contract-days...", flush=True)
    iv, status = black76.implied_vol(P, F, K, T, r, is_call)
    df["iv"] = iv
    df["iv_status"] = status

    g = black76.greeks(F, K, T, r, iv, is_call, S=df["spot"].to_numpy(dtype=float))
    for k in (
        "delta_f",
        "delta_s",
        "gamma_f",
        "gamma_s",
        "vega",
        "theta",
        "rho",
        "vanna",
        "vomma",
        "d1",
        "d2",
    ):
        df[k] = g[k]
    df["log_moneyness"] = np.log(K / F)

    # Exact virain liquid & OTM definitions
    df["liquid"] = (
        (df["contracts"].fillna(0) > 0)
        & (df["oi"].fillna(0) > 0)
        & (df["price"] >= 0.05)
        & (df["iv"].notna())
        & (df["fwd_source"] == "parity")
        & (df["dte"] <= 400)
    )
    df["otm"] = np.where(is_call, K >= F, K <= F)

    keep = [
        "date",
        "symbol",
        "expiry",
        "dte",
        "T",
        "strike",
        "opt_type",
        "price",
        "price_source",
        "close",
        "settle",
        "contracts",
        "oi",
        "chg_oi",
        "spot",
        "forward",
        "fwd_source",
        "n_pairs",
        "fwd_disp_bp",
        "r",
        "iv",
        "iv_status",
        "log_moneyness",
        "delta_f",
        "delta_s",
        "gamma_f",
        "gamma_s",
        "vega",
        "theta",
        "rho",
        "vanna",
        "vomma",
        "d1",
        "d2",
        "liquid",
        "otm",
    ]
    df = df[keep].sort_values(["date", "expiry", "strike", "opt_type"]).reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    for year, part in df.groupby(df["date"].dt.year):
        out_p = out_dir / f"banknifty_options_{year}.parquet"
        part.to_parquet(out_p, index=False, compression="zstd")
        print(
            f"  Wrote {out_p.name}: {len(part):,} rows | "
            f"liquid={part['liquid'].mean()*100:.1f}% | parity={(part['fwd_source']=='parity').mean()*100:.1f}%",
            flush=True,
        )

    print(f"Completed chain rebuild in {time.perf_counter() - t0:.1f}s")
    return df, fo, bn_spot


def validate_banknifty_chains(
    df: pd.DataFrame,
    fo: pd.DataFrame,
    out_json: Path = VALIDATION_OUT,
) -> dict[str, Any]:
    """Run independent Bank Nifty validation checks mirroring virain.validate."""
    n_rows = int(len(df))
    n_sessions = int(df["date"].nunique())
    date_start = df["date"].min().strftime("%Y-%m-%d")
    date_end = df["date"].max().strftime("%Y-%m-%d")
    liquid_rows = int(df["liquid"].sum())
    liquid_pct = float(df["liquid"].mean() * 100.0)
    iv_solved_all_pct = float(df["iv"].notna().mean() * 100.0)
    traded_mask = df["contracts"].fillna(0) > 0
    iv_solved_traded_pct = float(df.loc[traded_mask, "iv"].notna().mean() * 100.0)

    fwd_sources = (
        df.groupby(["date", "expiry"])["fwd_source"]
        .first()
        .value_counts()
        .to_dict()
    )
    fwd_sources = {str(k): int(v) for k, v in fwd_sources.items()}

    # Pre-Nov-2024 vs Post-Nov-2024 expiry regime check (SEBI weekly discontinuation)
    post_nov24 = df[df["date"] >= pd.Timestamp("2024-11-20")]
    pre_nov24 = df[df["date"] < pd.Timestamp("2024-11-20")]

    # 1. Put-call parity forward vs traded BANKNIFTY monthly futures
    fut = fo[(fo["opt_type"] == "FUT") & (fo["contracts"].fillna(0) > 0)][
        ["date", "expiry", "close"]
    ].rename(columns={"close": "fut_close"})
    par = (
        df[df["fwd_source"] == "parity"]
        .groupby(["date", "expiry"], as_index=False)
        .agg(forward=("forward", "first"), dte=("dte", "first"))
    )
    m = par.merge(fut, on=["date", "expiry"], how="inner")
    m["err_bp"] = (m["forward"] / m["fut_close"] - 1.0) * 1e4
    abs_err = m["err_bp"].abs()

    # 2. Black-76 solver re-pricing check on 100,000 sampled liquid rows
    liq_df = df[df["liquid"]]
    sample_n = min(100_000, len(liq_df))
    s = liq_df.sample(sample_n, random_state=42)
    rp = black76.price(
        s["forward"].to_numpy(float),
        s["strike"].to_numpy(float),
        s["T"].to_numpy(float),
        s["r"].to_numpy(float),
        s["iv"].to_numpy(float),
        (s["opt_type"] == "CE").to_numpy(),
    )
    reprice_err = np.abs(rp - s["price"].to_numpy(float))

    # 3. ATM 30-day IV vs India VIX correlation
    atm30 = atm_iv_term(df, target_dte=30)
    vix = pd.read_parquet(SPOT_DIR / "indiavix_daily.parquet")[["date", "close"]].rename(
        columns={"close": "vix"}
    )
    vix["date"] = pd.to_datetime(vix["date"]).dt.normalize()
    atm30["date"] = pd.to_datetime(atm30["date"]).dt.normalize()
    jv = atm30.merge(vix, on="date", how="inner").dropna()
    jv["atm_pct"] = jv["atm_iv"] * 100.0
    vix_corr = float(jv["atm_pct"].corr(jv["vix"]))
    bn_minus_vix_median = float((jv["atm_pct"] - jv["vix"]).median())

    # 4. OTM Volatility Smile (20-40 DTE, OTM liquid rows only)
    smile_sub = df[df["liquid"] & df["otm"] & df["dte"].between(20, 40)].copy()
    edges = [-0.30, -0.10, -0.05, -0.02, 0.02, 0.05, 0.10, 0.30]
    bins = pd.cut(smile_sub["log_moneyness"], edges)
    smile_table = []
    for b, grp in smile_sub.groupby(bins, observed=True):
        smile_table.append(
            {
                "log_moneyness_bucket": str(b),
                "n_rows": int(len(grp)),
                "median_iv_pct": round(float(grp["iv"].median() * 100.0), 3),
            }
        )

    # Sanity check: spot delta bounded in [-1.15, 1.15] (not 2.08 like the buggy file!)
    liq_delta_min = float(liq_df["delta_s"].min())
    liq_delta_max = float(liq_df["delta_s"].max())

    report: dict[str, Any] = {
        "symbol": "BANKNIFTY",
        "root_cause_fixed": (
            "virain/chain.py line 107 hardcoded spot_mod.load('NIFTY') for BANKNIFTY, "
            "causing K/S ~ 2.16 outside _MONEY_BAND (0.10), 0% parity forwards, 0.0% liquid rows, "
            "and ~2.16x corrupted delta_s. Fixed by joining true ^NSEBANK spot OHLC."
        ),
        "coverage": {
            "total_contract_days": n_rows,
            "sessions": n_sessions,
            "date_start": date_start,
            "date_end": date_end,
            "liquid_rows": liquid_rows,
            "liquid_pct": round(liquid_pct, 3),
            "iv_solved_all_pct": round(iv_solved_all_pct, 3),
            "iv_solved_traded_pct": round(iv_solved_traded_pct, 3),
            "pre_nov2024_liquid_pct": round(float(pre_nov24["liquid"].mean() * 100.0), 3),
            "post_nov2024_liquid_pct": round(float(post_nov24["liquid"].mean() * 100.0), 3),
            "forward_source_expiries": fwd_sources,
            "liquid_delta_s_range": [round(liq_delta_min, 4), round(liq_delta_max, 4)],
        },
        "forward_parity_vs_future": {
            "matched_monthly_expiries": int(len(m)),
            "abs_err_median_bp": round(float(abs_err.median()), 3),
            "abs_err_p90_bp": round(float(abs_err.quantile(0.90)), 3),
            "abs_err_p99_bp": round(float(abs_err.quantile(0.99)), 3),
            "signed_bias_bp": round(float(m["err_bp"].median()), 3),
        },
        "solver_repricing": {
            "sampled_liquid_rows": sample_n,
            "max_abs_error": float(np.nanmax(reprice_err)),
            "median_abs_error": float(np.nanmedian(reprice_err)),
        },
        "atm_iv_vs_india_vix": {
            "overlapping_sessions": int(len(jv)),
            "pearson_corr": round(vix_corr, 4),
            "bn_atm_iv_median_pct": round(float(jv["atm_pct"].median()), 3),
            "india_vix_median_pct": round(float(jv["vix"].median()), 3),
            "bn_minus_vix_median_vol_pts": round(bn_minus_vix_median, 3),
        },
        "otm_volatility_smile_20_40dte": smile_table,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== BANKNIFTY Black-76 Validation Report ===")
    print(f"Contract-days        : {n_rows:,} over {n_sessions:,} sessions ({date_start} -> {date_end})")
    print(
        f"Liquid rows          : {liquid_rows:,} ({liquid_pct:.2f}%) | "
        f"Pre-Nov24={pre_nov24['liquid'].mean()*100:.1f}%, Post-Nov24={post_nov24['liquid'].mean()*100:.1f}%"
    )
    print(f"IV solved            : {iv_solved_all_pct:.2f}% all | {iv_solved_traded_pct:.2f}% traded")
    print(f"Forward sources      : {fwd_sources}")
    print(f"Liquid delta_s range : [{liq_delta_min:.4f}, {liq_delta_max:.4f}]")
    print(
        f"Parity vs Future     : n={len(m):,} | median |err|={abs_err.median():.2f} bp | "
        f"p90={abs_err.quantile(0.90):.2f} bp | bias={m['err_bp'].median():+.2f} bp"
    )
    print(
        f"Solver re-pricing    : n={sample_n:,} | max={np.nanmax(reprice_err):.2e} | "
        f"median={np.nanmedian(reprice_err):.2e}"
    )
    print(
        f"ATM 30d IV vs VIX    : n={len(jv):,} | corr={vix_corr:.4f} | "
        f"BN ATM med={jv['atm_pct'].median():.2f}% vs VIX med={jv['vix'].median():.2f}% "
        f"(spread={bn_minus_vix_median:+.2f} vol pts)"
    )
    print("OTM Smile (20-40 DTE):")
    for row_s in smile_table:
        print(f"  {row_s['log_moneyness_bucket']:>16s}  {row_s['median_iv_pct']:6.2f}%  (n={row_s['n_rows']:,})")
    print(f"Saved report         : {out_json}")
    return report


def run() -> dict[str, Any]:
    df, fo, _ = build_banknifty_chains()
    return validate_banknifty_chains(df, fo)


if __name__ == "__main__":
    run()
