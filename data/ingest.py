"""Phase 1 Data Ingestion Pipeline for OptionEdge.

Loads NIFTY 50 daily spot OHLC, India VIX daily close, and NIFTY 50 options chain
parquet files (2021-2026) from local disk, aggregates options features to one row
per trading date under strict domain filters, inner-joins on date, saves
data/processed/nifty_merged.parquet, and logs metadata to option_edge.db.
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

SPOT_DIR = Path(
    r"D:\Vishwakarma\TY\EDI\nifty-options-greeks-main\nifty-options-greeks-main\data\spot"
)
CHAIN_DIR = Path(
    r"D:\Vishwakarma\TY\EDI\nifty-options-greeks-main\nifty-options-greeks-main\data\chain"
)
OUTPUT_PARQUET = PROJECT_ROOT / "data" / "processed" / "nifty_merged.parquet"


def load_spot_and_vix(spot_dir: Path = SPOT_DIR) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load NIFTY 50 daily OHLC and India VIX daily close from local parquet files."""
    nifty_path = spot_dir / "nifty_daily.parquet"
    vix_path = spot_dir / "indiavix_daily.parquet"

    if not nifty_path.exists():
        raise FileNotFoundError(f"Missing NIFTY daily parquet: {nifty_path}")
    if not vix_path.exists():
        raise FileNotFoundError(f"Missing India VIX daily parquet: {vix_path}")

    nifty = pd.read_parquet(nifty_path)[["date", "open", "high", "low", "close", "volume"]].copy()
    nifty["date"] = pd.to_datetime(nifty["date"]).dt.normalize()
    nifty = nifty.drop_duplicates(subset=["date"], keep="last").sort_values("date")

    vix = pd.read_parquet(vix_path)[["date", "close"]].copy()
    vix["date"] = pd.to_datetime(vix["date"]).dt.normalize()
    vix = (
        vix.rename(columns={"close": "vix_close"})
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
    )

    return nifty, vix, [str(nifty_path), str(vix_path)]


def _compute_atm_iv(sub: pd.DataFrame) -> float:
    """Compute ATM IV from liquid OTM options nearest to forward (or spot)."""
    valid = sub.dropna(subset=["iv"])
    if valid.empty:
        return np.nan

    ref = valid["forward"].fillna(valid["spot"])
    dist = (valid["strike"] - ref).abs()
    valid = valid.assign(_dist=dist)

    # Prefer averaging the closest OTM CE and closest OTM PE straddling forward
    ce = valid[valid["opt_type"] == "CE"]
    pe = valid[valid["opt_type"] == "PE"]
    atm_ivs: list[float] = []
    if not ce.empty:
        atm_ivs.append(float(ce.loc[ce["_dist"].idxmin(), "iv"]))
    if not pe.empty:
        atm_ivs.append(float(pe.loc[pe["_dist"].idxmin(), "iv"]))
    if atm_ivs:
        return float(np.mean(atm_ivs))

    return float(valid.nsmallest(2, "_dist")["iv"].mean())


def _compute_otm_wing_iv(sub: pd.DataFrame, opt_type: str) -> float:
    """Compute ~2%-5% OTM Put or Call IV from liquid OTM options of the near expiry."""
    valid = sub[(sub["opt_type"] == opt_type) & sub["iv"].notna()].copy()
    if valid.empty:
        return np.nan

    ref = valid["forward"].fillna(valid["spot"])
    moneyness_pct = (valid["strike"] - ref) / ref
    valid["_m_pct"] = moneyness_pct

    if opt_type == "PE":
        primary = valid[(valid["_m_pct"] >= -0.05) & (valid["_m_pct"] <= -0.02)]
        if not primary.empty:
            return float(primary["iv"].mean())
        # Fallback: closest liquid OTM put to -3.5% within [-8%, -1%]
        fallback = valid[(valid["_m_pct"] >= -0.08) & (valid["_m_pct"] <= -0.01)]
        if not fallback.empty:
            idx = (fallback["_m_pct"] - (-0.035)).abs().idxmin()
            return float(fallback.loc[idx, "iv"])
    else:
        primary = valid[(valid["_m_pct"] >= 0.02) & (valid["_m_pct"] <= 0.05)]
        if not primary.empty:
            return float(primary["iv"].mean())
        # Fallback: closest liquid OTM call to +3.5% within [1%, 8%]
        fallback = valid[(valid["_m_pct"] >= 0.01) & (valid["_m_pct"] <= 0.08)]
        if not fallback.empty:
            idx = (fallback["_m_pct"] - 0.035).abs().idxmin()
            return float(fallback.loc[idx, "iv"])

    return np.nan


def aggregate_options_chain(chain_dir: Path = CHAIN_DIR) -> tuple[pd.DataFrame, list[str]]:
    """Aggregate all nifty_options_*.parquet files to one row per trading date."""
    pattern = str(chain_dir / "nifty_options_*.parquet")
    chain_files = sorted(glob.glob(pattern))
    if not chain_files:
        raise FileNotFoundError(f"No nifty_options_*.parquet files found in {chain_dir}")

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

        # Filter to liquid options upfront (all three feature groups require liquid == True)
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

            # 3. ATM Greeks (liquid == True, nearest expiry with dte >= 2, strike closest to forward/spot)
            liq_dte = day_df[day_df["dte"] >= 2]
            atm_delta_ce = np.nan
            atm_gamma = np.nan
            atm_vega = np.nan
            atm_theta = np.nan
            atm_vanna = np.nan

            if not liq_dte.empty:
                near_exp_greeks = liq_dte["expiry"].min()
                near_greeks = liq_dte[liq_dte["expiry"] == near_exp_greeks].copy()

                # Use CE at strike closest to forward (fallback spot) with valid Greeks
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


def run_ingestion(
    spot_dir: Path = SPOT_DIR,
    chain_dir: Path = CHAIN_DIR,
    output_path: Path = OUTPUT_PARQUET,
    db_path: Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Run full Phase 1 ingestion, save merged parquet, and log metadata to SQLite."""
    nifty, vix, spot_files = load_spot_and_vix(spot_dir)
    options_daily, chain_files = aggregate_options_chain(chain_dir)

    merged = (
        nifty.merge(vix, on="date", how="inner")
        .merge(options_daily, on="date", how="inner")
        .sort_values("date", ascending=True)
        .reset_index(drop=True)
    )

    assert merged["date"].is_monotonic_increasing, "Dates must be strictly ascending"
    assert merged["date"].is_unique, "Duplicate dates found in merged dataset"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(output_path, index=False)

    null_pcts = (merged.isna().mean() * 100.0).to_dict()
    date_start = merged["date"].min().strftime("%Y-%m-%d")
    date_end = merged["date"].max().strftime("%Y-%m-%d")

    record_id = log_dataset_metadata(
        dataset_name="nifty_merged",
        file_path=output_path,
        row_count=len(merged),
        columns=list(merged.columns),
        date_start=date_start,
        date_end=date_end,
        null_percentages=null_pcts,
        source_files=spot_files + chain_files,
        db_path=db_path,
    )

    print("=== OptionEdge Phase 1 Ingestion Complete ===")
    print(f"Saved parquet : {output_path}")
    print(f"SQLite log id : {record_id} ({db_path})")
    print(f"Final rows    : {len(merged)}")
    print(f"Date range    : {date_start} to {date_end}")
    print(f"Columns ({len(merged.columns)})  : {list(merged.columns)}")
    print("\nNull percentages (%):")
    for col, pct in null_pcts.items():
        print(f"  {col:20s}: {pct:.3f}%")
    print("\nFirst 3 rows:")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print(merged.head(3).to_string(index=False))

    return merged


if __name__ == "__main__":
    run_ingestion()
