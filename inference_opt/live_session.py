"""Sprint B (Deliverable 1): Live Latest-Session Inference Engine for OptionEdge.

Fetches the latest ~110 calendar days (>= 40 trading sessions) of live market data
from Yahoo Finance strictly on demand (never on app startup), recomputes strictly
backward-looking price/volatility/macro features (with strict shift(1) lag on all
non-Indian global macro tickers), pairs them with the latest cached options
microstructure baseline (plus optional live user overrides for pcr_oi, atm_iv,
iv_skew, atm_gamma), renders a fresh 30-bar 224x224 plain candlestick chart in
memory, and executes live ONNX INT8 inference + on-demand ViT CLS attention overlay.
"""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import mplfinance as mpf  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yfinance as yf  # noqa: E402
from PIL import Image  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from charts.render import BG_COLOR, IMG_SIZE, _get_mpf_style  # noqa: E402
from ensemble.fusion_v3 import TOP20_V3_FEATURES  # noqa: E402
from features.engineer import _compute_rsi  # noqa: E402
from inference_opt.export_and_quantize import load_pytorch_fusion_model  # noqa: E402
from inference_opt.predictor import OptionEdgePredictor  # noqa: E402
from models.explainability import generate_vit_attention_overlay  # noqa: E402

GLOBAL_TICKERS = {
    "sp500": "^GSPC",
    "nasdaq": "^IXIC",
    "us_vix": "^VIX",
    "usdinr": "INR=X",
    "brent": "BZ=F",
    "us10y": "^TNX",
}


def render_plain_chart_in_memory(ohlc_30: pd.DataFrame) -> Image.Image:
    """Render an exact 224x224 RGB plain 30-bar dark candlestick chart strictly in memory."""
    if len(ohlc_30) < 30:
        raise ValueError(f"Expected >= 30 OHLC bars, got {len(ohlc_30)}")
    win = ohlc_30.tail(30).copy()
    idx = pd.DatetimeIndex(pd.to_datetime(win["date"]))
    ohlc = pd.DataFrame(
        {
            "Open": win["open"].to_numpy(dtype=np.float64),
            "High": win["high"].to_numpy(dtype=np.float64),
            "Low": win["low"].to_numpy(dtype=np.float64),
            "Close": win["close"].to_numpy(dtype=np.float64),
        },
        index=idx,
    )
    mpf_style = _get_mpf_style()
    fig, axes = mpf.plot(
        ohlc,
        type="candle",
        style=mpf_style,
        volume=False,
        axisoff=True,
        figsize=(2.24, 2.24),
        tight_layout=False,
        scale_padding=0.0,
        returnfig=True,
        update_width_config={"candle_linewidth": 0.8, "candle_width": 0.65},
    )
    fig.set_dpi(100)
    fig.patch.set_facecolor(BG_COLOR)
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0, wspace=0.0, hspace=0.0)
    for ax in axes:
        ax.set_position([0.0, 0.0, 1.0, 1.0])
        ax.set_facecolor(BG_COLOR)
        ax.axis("off")
        ax.margins(x=0.02, y=0.05)

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    img = Image.fromarray(rgba, mode="RGBA").convert("RGB")
    if img.size != IMG_SIZE:
        img = img.resize(IMG_SIZE, Image.Resampling.LANCZOS)
    plt.close(fig)
    return img


def _download_ohlc_df(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download clean daily OHLC dataframe normalized to tz-naive dates."""
    raw = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError(f"Empty Yahoo Finance response for {ticker}")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw.rename(columns=str.lower).reset_index()
    date_col = "date" if "date" in df.columns else ("Date" if "Date" in df.columns else df.columns[0])
    df = df.rename(columns={date_col: "date"})
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    cols = [c for c in ("date", "open", "high", "low", "close") if c in df.columns]
    df = (
        df[cols]
        .dropna(subset=["open", "high", "low", "close"])
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
    return df


def compute_live_features_from_frames(
    *,
    target_df: pd.DataFrame,
    peer_df: pd.DataFrame,
    vix_df: pd.DataFrame,
    macro_frames: Mapping[str, pd.DataFrame],
    base_options_row: Mapping[str, float],
    index_name: str = "NIFTY 50",
    custom_options_overrides: Mapping[str, float] | None = None,
) -> tuple[dict[str, float], pd.DataFrame, dict[str, Any]]:
    """Compute strictly backward-looking Top-20 features + strict shift(1) global macro alignment.

    Designed to be 100% deterministic and unit-testable offline using cached frames.
    """
    is_bn = index_name.upper().startswith("BANK")
    work = target_df[["date", "open", "high", "low", "close"]].copy()
    work["date"] = pd.to_datetime(work["date"]).dt.normalize().astype("datetime64[ns]")
    work = work.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    if len(work) < 30:
        raise ValueError(f"Need >= 30 trading sessions for indicators + chart, got {len(work)}")

    # Align same-day IST peer index & India VIX via strictly backward merge_asof
    p_df = peer_df[["date", "close"]].rename(columns={"close": "peer_close"}).copy()
    p_df["date"] = pd.to_datetime(p_df["date"]).dt.normalize().astype("datetime64[ns]")
    p_df = p_df.sort_values("date").drop_duplicates("date", keep="last")

    v_df = vix_df[["date", "close"]].rename(columns={"close": "vix_close"}).copy()
    v_df["date"] = pd.to_datetime(v_df["date"]).dt.normalize().astype("datetime64[ns]")
    v_df = v_df.sort_values("date").drop_duplicates("date", keep="last")

    work = pd.merge_asof(work, p_df, on="date", direction="backward")
    work = pd.merge_asof(work, v_df, on="date", direction="backward")

    # Align ALL global macro series and enforce strict shift(1) (zero look-ahead)
    for key in GLOBAL_TICKERS:
        m_df = macro_frames[key][["date", "close"]].rename(columns={"close": f"{key}_raw"}).copy()
        m_df["date"] = pd.to_datetime(m_df["date"]).dt.normalize().astype("datetime64[ns]")
        m_df = m_df.sort_values("date").drop_duplicates("date", keep="last")
        work = pd.merge_asof(work, m_df, on="date", direction="backward")
        work[f"{key}_lag1"] = work[f"{key}_raw"].shift(1)

    close = work["close"]
    open_ = work["open"]
    high = work["high"]
    low = work["low"]

    # Price & volatility features (strictly <= t)
    work["ret_1d"] = close.pct_change(1)
    work["ret_5d"] = close.pct_change(5)
    work["log_ret_1d"] = np.log(close / close.shift(1))
    work["intraday_range"] = (high - low) / close
    work["candle_body"] = (close - open_) / close
    work["gap_open"] = (open_ - close.shift(1)) / close.shift(1)
    work["sma_20_ratio"] = close / close.rolling(20, min_periods=20).mean() - 1.0
    work["rsi_14"] = _compute_rsi(close, period=14)
    work["realized_vol_20d"] = work["log_ret_1d"].rolling(20, min_periods=20).std() * np.sqrt(252.0)

    # Peer-index lead-lag (same 3:30 PM IST close)
    work["peer_ret_1d"] = work["peer_close"].pct_change(1)
    work["peer_ret_5d"] = work["peer_close"].pct_change(5)
    work["peer_rs_5d"] = work["peer_ret_5d"] - work["ret_5d"]

    # Lagged global macro features (strictly <= t-1)
    work["sp500_ret_1d_lag1"] = work["sp500_lag1"].pct_change(1)
    work["us_vix_lag1"] = work["us_vix_lag1"]
    work["india_us_vix_spread"] = work["vix_close"] - work["us_vix_lag1"]
    work["usdinr_ret_1d_lag1"] = work["usdinr_lag1"].pct_change(1)

    latest = work.iloc[-1]

    # Options microstructure: start from latest verified disk baseline + apply optional live overrides
    overrides = dict(custom_options_overrides or {})
    atm_iv = float(overrides.get("atm_iv", base_options_row["atm_iv"]))
    pcr_oi = float(overrides.get("pcr_oi", base_options_row["pcr_oi"]))
    iv_skew = float(overrides.get("iv_skew", base_options_row["iv_skew"]))
    atm_gamma = float(overrides.get("atm_gamma", base_options_row["atm_gamma"]))

    # Scale gamma_oi_imbalance proportionally if atm_gamma was overridden
    base_gamma = max(float(base_options_row["atm_gamma"]), 1e-9)
    gamma_oi_imbalance = float(base_options_row["gamma_oi_imbalance"]) * (atm_gamma / base_gamma)
    iv_rv_spread = atm_iv - float(latest["realized_vol_20d"])

    feature_dict: dict[str, float] = {
        "gamma_oi_imbalance": gamma_oi_imbalance,
        "atm_gamma": atm_gamma,
        "pcr_oi": pcr_oi,
        "iv_skew": iv_skew,
        "iv_rv_spread": iv_rv_spread,
        "atm_delta_ce": float(base_options_row["atm_delta_ce"]),
        "pcr_oi_z20": float(base_options_row["pcr_oi_z20"]),
        "atm_iv_chg_1d": atm_iv - float(base_options_row["atm_iv"]),
        "oi_net_change_ratio": float(base_options_row["oi_net_change_ratio"]),
        "gap_open": float(latest["gap_open"]),
        "intraday_range": float(latest["intraday_range"]),
        "candle_body": float(latest["candle_body"]),
        "sma_20_ratio": float(latest["sma_20_ratio"]),
        "ret_1d": float(latest["ret_1d"]),
        "rsi_14": float(latest["rsi_14"]),
        "sp500_ret_1d_lag1": float(latest["sp500_ret_1d_lag1"]),
        "india_us_vix_spread": float(latest["india_us_vix_spread"]),
        "usdinr_ret_1d_lag1": float(latest["usdinr_ret_1d_lag1"]),
    }

    if is_bn:
        feature_dict["nifty_bn_rs_5d"] = float(latest["peer_rs_5d"])
        feature_dict["nifty_ret_1d"] = float(latest["peer_ret_1d"])
    else:
        feature_dict["bn_nifty_rs_5d"] = float(latest["peer_rs_5d"])
        feature_dict["bn_ret_1d"] = float(latest["peer_ret_1d"])

    # Sanity check: zero NaNs / Infs
    for k, v in feature_dict.items():
        if not np.isfinite(v):
            feature_dict[k] = 0.0

    telemetry = {
        "session_date": pd.Timestamp(latest["date"]).strftime("%Y-%m-%d"),
        "spot_close": float(latest["close"]),
        "ret_1d_pct": float(latest["ret_1d"]) * 100.0,
        "vix_close": float(latest["vix_close"]),
        "us_vix_lag1": float(latest["us_vix_lag1"]),
        "realized_vol_20d": float(latest["realized_vol_20d"]),
        "atm_iv": atm_iv,
        "pcr_oi": pcr_oi,
        "iv_skew": iv_skew,
        "atm_gamma": atm_gamma,
        "peer_rs_5d": float(latest["peer_rs_5d"]),
        "usdinr_ret_1d_lag1": float(latest["usdinr_ret_1d_lag1"]),
        "n_sessions_fetched": int(len(work)),
    }
    return feature_dict, work.tail(30).reset_index(drop=True), telemetry


def get_latest_options_baseline(index_name: str = "NIFTY 50") -> dict[str, Any]:
    """Read the most recent verified options microstructure row from local dataset parquet."""
    is_bn = index_name.upper().startswith("BANK")
    ds_path = PROJECT_ROOT / "features" / ("banknifty_dataset.parquet" if is_bn else "dataset.parquet")
    ds = pd.read_parquet(ds_path).sort_values("date").reset_index(drop=True)
    last = ds.iloc[-1]
    return {
        "baseline_date": pd.to_datetime(last["date"]).strftime("%Y-%m-%d"),
        "pcr_oi": float(last["pcr_oi"]),
        "atm_iv": float(last["atm_iv"]),
        "iv_skew": float(last["iv_skew"]),
        "atm_gamma": float(last["atm_gamma"]),
        "gamma_oi_imbalance": float(last["gamma_oi_imbalance"]),
        "atm_delta_ce": float(last["atm_delta_ce"]),
        "pcr_oi_z20": float(last["pcr_oi_z20"]),
        "oi_net_change_ratio": float(last["oi_net_change_ratio"]),
    }


def fetch_and_predict_live(
    index_name: str = "NIFTY 50",
    custom_options_overrides: Mapping[str, float] | None = None,
    buy_ce_thresh: float = 0.52,
    buy_pe_thresh: float = 0.48,
    predictor: OptionEdgePredictor | None = None,
    pt_model: Any | None = None,
) -> dict[str, Any]:
    """Fetch latest live market data via yfinance, render 30-bar chart in memory, and score via ONNX INT8."""
    try:
        is_bn = index_name.upper().startswith("BANK")
        target_ticker = "^NSEBANK" if is_bn else "^NSEI"
        peer_ticker = "^NSEI" if is_bn else "^NSEBANK"

        end_dt = datetime.now() + timedelta(days=2)
        start_dt = end_dt - timedelta(days=115)  # ensures >= 40 trading sessions even across holidays
        start_str = start_dt.strftime("%Y-%m-%d")
        end_str = end_dt.strftime("%Y-%m-%d")

        target_df = _download_ohlc_df(target_ticker, start_str, end_str)
        peer_df = _download_ohlc_df(peer_ticker, start_str, end_str)
        vix_df = _download_ohlc_df("^INDIAVIX", start_str, end_str)
        macro_frames = {k: _download_ohlc_df(tkr, start_str, end_str) for k, tkr in GLOBAL_TICKERS.items()}

        base_opts = get_latest_options_baseline(index_name)
        feature_dict, ohlc_30, telemetry = compute_live_features_from_frames(
            target_df=target_df,
            peer_df=peer_df,
            vix_df=vix_df,
            macro_frames=macro_frames,
            base_options_row=base_opts,
            index_name=index_name,
            custom_options_overrides=custom_options_overrides,
        )

        chart_img = render_plain_chart_in_memory(ohlc_30)

        if predictor is None:
            if is_bn:
                predictor = OptionEdgePredictor(
                    model_path=PROJECT_ROOT / "inference_opt" / "artifacts" / "banknifty" / "option_edge_int8.onnx",
                    scaler_path=PROJECT_ROOT / "models" / "checkpoints" / "banknifty" / "fusion_scaler_v3.joblib",
                    feature_config_path=PROJECT_ROOT / "features" / "banknifty_feature_config.json",
                    buy_ce_thresh=buy_ce_thresh,
                    buy_pe_thresh=buy_pe_thresh,
                )
            else:
                predictor = OptionEdgePredictor(
                    model_path=PROJECT_ROOT / "inference_opt" / "artifacts" / "option_edge_int8.onnx",
                    scaler_path=PROJECT_ROOT / "models" / "checkpoints" / "fusion_scaler_v3.joblib",
                    feature_config_path=PROJECT_ROOT / "features" / "feature_config.json",
                    buy_ce_thresh=buy_ce_thresh,
                    buy_pe_thresh=buy_pe_thresh,
                )

        ckpt_path = (
            PROJECT_ROOT / "models" / "checkpoints" / "banknifty" / "multimodal_fusion_final.pt"
            if is_bn
            else PROJECT_ROOT / "models" / "checkpoints" / "multimodal_fusion_final.pt"
        )
        if pt_model is None:
            pt_model, _ = load_pytorch_fusion_model(ckpt_path, device="cpu", disable_fused_attn=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_png = Path(tmpdir) / f"{telemetry['session_date']}.png"
            chart_img.save(tmp_png, format="PNG")
            pred = predictor.predict_single(tmp_png, feature_dict)
            attn_img = generate_vit_attention_overlay(tmp_png, model=pt_model, alpha=0.48)

        prob_up = float(pred["prob_up"])
        if prob_up >= buy_ce_thresh:
            signal = "BUY_CE"
        elif prob_up <= buy_pe_thresh:
            signal = "BUY_PE"
        else:
            signal = "NO_TRADE"

        return {
            "ok": True,
            "index_name": index_name,
            "session_date": telemetry["session_date"],
            "options_baseline_date": base_opts["baseline_date"],
            "prob_up": prob_up,
            "signal": signal,
            "confidence": round(abs(prob_up - 0.5) * 2.0, 6),
            "latency_ms": float(pred["latency_ms"]),
            "model_precision": str(pred["model_precision"]),
            "features": feature_dict,
            "telemetry": telemetry,
            "chart_image": chart_img,
            "attention_image": attn_img,
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "index_name": index_name,
            "error": f"Live market fetch unavailable ({type(exc).__name__}: {exc})",
        }


if __name__ == "__main__":
    res = fetch_and_predict_live("NIFTY 50")
    if res["ok"]:
        print("=== OptionEdge Live Market Session Smoke Test (NIFTY 50) ===")
        print(f"Latest Session  : {res['session_date']} (n_sessions={res['telemetry']['n_sessions_fetched']})")
        print(f"Spot Close      : {res['telemetry']['spot_close']:,.2f} ({res['telemetry']['ret_1d_pct']:+.2f}%)")
        print(f"India VIX       : {res['telemetry']['vix_close']:.2f} | US VIX (lag1): {res['telemetry']['us_vix_lag1']:.2f}")
        print(f"Options Baseline: {res['options_baseline_date']} (PCR={res['telemetry']['pcr_oi']:.3f}, Skew={res['telemetry']['iv_skew']*100:+.2f}%)")
        print(f"ONNX INT8 Output: P(Up)={res['prob_up']:.4f} | Signal={res['signal']} | Latency={res['latency_ms']:.2f} ms")
        print(f"Chart / Attn    : {res['chart_image'].size} {res['chart_image'].mode} / {res['attention_image'].size} {res['attention_image'].mode}")
    else:
        print(f"LIVE SMOKE TEST FAILED: {res['error']}")
        sys.exit(1)
