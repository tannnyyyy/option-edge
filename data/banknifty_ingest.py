"""Step A1 (Part 2): Daily BANKNIFTY Options + Spot + VIX Ingestion Pipeline.

Aggregates `data/processed/banknifty_chain/banknifty_options_*.parquet` to one row
per trading day using the EXACT same domain filters as NIFTY 50 (`data/ingest.py`),
joins `data/processed/banknifty_spot_daily.parquet` and `indiavix_daily.parquet`,
saves `data/processed/banknifty_merged.parquet`, and logs metadata to SQLite.
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.db import DEFAULT_DB_PATH, log_dataset_metadata  # noqa: E402
from data.ingest import _compute_atm_iv, _compute_otm_wing_iv  # noqa: E402

SPOT_DIR = Path(
    r"D:\Vishwakarma\TY\EDI\nifty-options-greeks-main\nifty-options-greeks-main\data\spot"
)
BN_SPOT_PATH = PROJECT_ROOT / "data" / "processed" / "banknifty_spot_daily.parquet"
BN_CHAIN_DIR = PROJECT_ROOT / "data" / "processed" / "banknifty_chain"
OUTPUT_PARQUET = PROJECT_ROOT / "data" / "processed" / "banknifty_merged.parquet"


def load_banknifty_spot_and_vix(
    bn_spot_path: Path = BN_SPOT_PATH,
    spot_dir: Path = SPOT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load ^NSEBANK daily OHLCV and India VIX daily close."""
    vix_path = spot_dir / "indiavix_daily.parquet"
    if not bn_spot_path.exists():
        raise FileNotFoundError(f"Missing BANKNIFTY spot parquet: {bn_spot_path}")
    if not vix_path.exists():
        raise FileNotFoundError(f"Missing India VIX daily parquet: {vix_path}")

    bn = pd.read_parquet(bn_spot_path)[["date", "open", "high", "low", "close", "volume"]].copy()
    bn["date"] = pd.to_datetime(bn["date"]).dt.normalize()
    bn = bn.drop_duplicates(subset=["date"], keep="last").sort_values("date")

    vix = pd.read_parquet(vix_path)[["date", "close"]].copy()
    vix["date"] = pd.to_datetime(vix["date"]).dt.normalize()
    vix = (
        vix.rename(columns={"close": "vix_close"})
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
    )
    return bn, vix, [str(bn_spot_path), str(vix_path)]


def aggregate_banknifty_options_chain(
    chain_dir: Path = BN_CHAIN_DIR,
) -> tuple[pd.DataFrame, list[str]]:
    """Aggregate all solved banknifty_options_*.parquet files to one row per session."""
    pattern = str(chain_dir / "banknifty_options_*.parquet")
    chain_files = sorted(glob.glob(pattern))
    if not chain_files:
        raise FileNotFoundError(f"No banknifty_options_*.parquet files found in {chain_dir}")

    needed_cols = [
        "date",
        "expiry",
        "dte",
        "strike",
        "opt_type",
        "contracts",
        "oi",
        "chg_oi",
        "spot",
        "forward",
        "iv",
        "delta_s",
        "delta_f",
        "gamma_s",
        "gamma_f",
        "vega",
        "theta",
        "vanna",
        "liquid",
        "otm",
    ]

    daily_records: list[dict[str, object]] = []

    for fpath in chain_files:
        df = pd.read_parquet(fpath, columns=needed_cols)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["expiry"] = pd.to_datetime(df["expiry"]).dt.normalize()

        liq = df[df["liquid"] == True].copy()  # noqa: E712

        for dt, day_df in liq.groupby("date", sort=True):
            # 1. Flow features (liquid == True, across all expiries)
            ce_all = day_df[day_df["opt_type"] == "CE"]
            pe_all = day_df[day_df["opt_type"] == "PE"]

            total_oi_ce = float(ce_all["oi"].sum())
            total_oi_pe = float(pe_all["oi"].sum())
            pcr_oi = total_oi_pe / total_oi_ce if total_oi_ce > 0 else np.nan

            total_vol_ce = float(ce_all["contracts"].sum())
            total_vol_pe = float(pe_all["contracts"].sum())
            pcr_vol = total_vol_pe / total_vol_ce if total_vol_ce > 0 else np.nan

            oi_change_ce = float(ce_all["chg_oi"].sum())
            oi_change_pe = float(pe_all["chg_oi"].sum())

            # 2. Volatility & Skew features (liquid == True & otm == True, dte >= 2)
            otm_dte = day_df[(day_df["otm"] == True) & (day_df["dte"] >= 2)]  # noqa: E712
            atm_iv = np.nan
            otm_put_iv = np.nan
            otm_call_iv = np.nan
            iv_skew = np.nan
            iv_term_structure = np.nan

            if not otm_dte.empty:
                expiries = np.sort(otm_dte["expiry"].unique())
                near_exp = expiries[0]
                near_otm = otm_dte[otm_dte["expiry"] == near_exp]

                atm_iv = _compute_atm_iv(near_otm)
                otm_put_iv = _compute_otm_wing_iv(near_otm, "PE")
                otm_call_iv = _compute_otm_wing_iv(near_otm, "CE")
                if not np.isnan(otm_put_iv) and not np.isnan(otm_call_iv):
                    iv_skew = otm_put_iv - otm_call_iv

                if len(expiries) >= 2:
                    next_exp = expiries[1]
                    next_otm = otm_dte[otm_dte["expiry"] == next_exp]
                    next_atm_iv = _compute_atm_iv(next_otm)
                    if not np.isnan(next_atm_iv) and not np.isnan(atm_iv):
                        iv_term_structure = next_atm_iv - atm_iv

            # 3. ATM Greeks (liquid == True, nearest expiry with dte >= 2)
            liq_dte = day_df[day_df["dte"] >= 2]
            atm_delta_ce = np.nan
            atm_gamma = np.nan
            atm_vega = np.nan
            atm_theta = np.nan
            atm_vanna = np.nan

            if not liq_dte.empty:
                near_exp_greeks = liq_dte["expiry"].min()
                near_greeks = liq_dte[liq_dte["expiry"] == near_exp_greeks].copy()

                ce_near = near_greeks[near_greeks["opt_type"] == "CE"].copy()
                ce_near["delta_use"] = ce_near["delta_s"].fillna(ce_near["delta_f"])
                ce_near["gamma_use"] = ce_near["gamma_s"].fillna(ce_near["gamma_f"])
                ce_valid = ce_near.dropna(subset=["delta_use", "gamma_use", "vega", "theta", "vanna"])

                if not ce_valid.empty:
                    ref = ce_valid["forward"].fillna(ce_valid["spot"])
                    closest_idx = (ce_valid["strike"] - ref).abs().idxmin()
                    row = ce_valid.loc[closest_idx]
                    atm_delta_ce = float(row["delta_use"])
                    atm_gamma = float(row["gamma_use"])
                    atm_vega = float(row["vega"])
                    atm_theta = float(row["theta"])
                    atm_vanna = float(row["vanna"])

            daily_records.append(
                {
                    "date": dt,
                    "total_oi_ce": total_oi_ce,
                    "total_oi_pe": total_oi_pe,
                    "pcr_oi": pcr_oi,
                    "total_vol_ce": total_vol_ce,
                    "total_vol_pe": total_vol_pe,
                    "pcr_vol": pcr_vol,
                    "oi_change_ce": oi_change_ce,
                    "oi_change_pe": oi_change_pe,
                    "atm_iv": atm_iv,
                    "otm_put_iv": otm_put_iv,
                    "otm_call_iv": otm_call_iv,
                    "iv_skew": iv_skew,
                    "iv_term_structure": iv_term_structure,
                    "atm_delta_ce": atm_delta_ce,
                    "atm_gamma": atm_gamma,
                    "atm_vega": atm_vega,
                    "atm_theta": atm_theta,
                    "atm_vanna": atm_vanna,
                }
            )

    options_daily = (
        pd.DataFrame(daily_records)
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
    return options_daily, chain_files


def run_banknifty_ingestion(
    bn_spot_path: Path = BN_SPOT_PATH,
    spot_dir: Path = SPOT_DIR,
    chain_dir: Path = BN_CHAIN_DIR,
    output_path: Path = OUTPUT_PARQUET,
    db_path: Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Run full Bank Nifty daily ingestion, save banknifty_merged.parquet, log to SQLite."""
    bn_spot, vix, spot_files = load_banknifty_spot_and_vix(bn_spot_path, spot_dir)
    options_daily, chain_files = aggregate_banknifty_options_chain(chain_dir)

    merged = (
        bn_spot.merge(vix, on="date", how="inner")
        .merge(options_daily, on="date", how="inner")
        .sort_values("date", ascending=True)
        .reset_index(drop=True)
    )

    assert merged["date"].is_monotonic_increasing, "Dates must be strictly ascending"
    assert merged["date"].is_unique, "Duplicate dates found in banknifty_merged"

    raw_null_pcts = (merged.isna().mean() * 100.0).to_dict()

    # Strictly causal backward-only forward-fill ONLY if a sparse expiry day lacks a wing/term quote
    opt_cols = [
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
    ]
    n_ffilled = int(merged[opt_cols].isna().sum().sum())
    if n_ffilled > 0:
        merged[opt_cols] = merged[opt_cols].ffill(limit=2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(output_path, index=False)

    final_null_pcts = (merged.isna().mean() * 100.0).to_dict()
    date_start = merged["date"].min().strftime("%Y-%m-%d")
    date_end = merged["date"].max().strftime("%Y-%m-%d")

    record_id = log_dataset_metadata(
        dataset_name="banknifty_merged",
        file_path=output_path,
        row_count=len(merged),
        columns=list(merged.columns),
        date_start=date_start,
        date_end=date_end,
        null_percentages=final_null_pcts,
        source_files=spot_files + chain_files,
        db_path=db_path,
    )

    print("=== Step A1 (2/4): BANKNIFTY Daily Ingestion Complete ===")
    print(f"Saved parquet     : {output_path}")
    print(f"SQLite log id     : {record_id}")
    print(f"Final rows        : {len(merged):,} ({date_start} -> {date_end})")
    print(f"Raw option NaNs   : {n_ffilled} cell(s) (causal ffill limit=2 applied if >0)")
    nonzero_raw = {k: round(v, 3) for k, v in raw_null_pcts.items() if v > 0}
    print(f"Raw null cols (%) : {nonzero_raw if nonzero_raw else 'None (0.000%)'}")
    nonzero_fin = {k: round(v, 3) for k, v in final_null_pcts.items() if v > 0}
    print(f"Post null cols (%): {nonzero_fin if nonzero_fin else 'None (0.000%)'}")
    return merged


if __name__ == "__main__":
    run_banknifty_ingestion()
