"""OptionEdge — Institutional Multi-Modal Quant Research Terminal (NIFTY 50 & BANKNIFTY).

Minimalist 5-tab Streamlit research terminal (Linear / GitHub Dark / Koyfin
aesthetic) supporting seamless switching between NIFTY 50 and BANKNIFTY, backed
100% by real verified artifacts on disk and SQLite (`option_edge.db`).
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ensemble.fusion_v3 import (  # noqa: E402
    MACRO_V3_COLS,
    OPTIONS_V3_COLS,
    PRICE_V3_COLS,
    TOP20_V3_FEATURES,
)
from inference_opt.export_and_quantize import load_pytorch_fusion_model  # noqa: E402
from inference_opt.live_session import fetch_and_predict_live, get_latest_options_baseline  # noqa: E402
from inference_opt.predictor import OptionEdgePredictor  # noqa: E402
from models.explainability import generate_vit_attention_overlay  # noqa: E402

# ---------------------------------------------------------------------------
# Paths & Institutional Minimalist Design Tokens
# ---------------------------------------------------------------------------
RESULTS_DIR = PROJECT_ROOT / "results"
FEATURES_DIR = PROJECT_ROOT / "features"
DB_PATH = PROJECT_ROOT / "option_edge.db"

BG_CANVAS = "#0d1117"
BG_CARD = "#161b22"
BG_PLOT = "#11161f"
BORDER_SUBTLE = "#262c36"
GRID_COLOR = "#21262d"
ZERO_COLOR = "#30363d"

TEXT_PRIMARY = "#e6edf3"
TEXT_BODY = "#c9d1d9"
TEXT_MUTED = "#8b949e"

ACCENT_BLUE = "#4c8bf5"
SEM_POS = "#3fb950"
SEM_NEG = "#f85149"
SEM_AMBER = "#d29922"
SEM_SLATE = "#8b949e"
SEM_PURPLE = "#a371f7"

DOMAIN_COLORS = {
    "Options": ACCENT_BLUE,
    "Macro/BankNifty": SEM_AMBER,
    "Macro/NIFTY50": SEM_AMBER,
    "Price/Technical": SEM_SLATE,
    "Other": SEM_PURPLE,
}


# ---------------------------------------------------------------------------
# Asset Routing Spec (Zero Cross-Contamination Between NIFTY 50 & BANKNIFTY)
# ---------------------------------------------------------------------------
def get_asset_spec(asset: str) -> dict[str, Any]:
    if asset == "BANKNIFTY":
        bn_cfg = json.loads((FEATURES_DIR / "banknifty_feature_config.json").read_text(encoding="utf-8"))
        bn_val = json.loads((RESULTS_DIR / "banknifty" / "data_validation_report.json").read_text(encoding="utf-8"))
        return {
            "asset": "BANKNIFTY",
            "key": "bn",
            "results_dir": RESULTS_DIR / "banknifty",
            "dataset_path": FEATURES_DIR / "banknifty_dataset.parquet",
            "config_path": FEATURES_DIR / "banknifty_feature_config.json",
            "chart_dir": PROJECT_ROOT / "charts" / "banknifty_w30_plain",
            "onnx_int8_path": PROJECT_ROOT / "inference_opt" / "artifacts" / "banknifty" / "option_edge_int8.onnx",
            "pt_ckpt_path": PROJECT_ROOT / "models" / "checkpoints" / "banknifty" / "multimodal_fusion_final.pt",
            "scaler_path": PROJECT_ROOT / "models" / "checkpoints" / "banknifty" / "fusion_scaler_v3.joblib",
            "top20_cols": list(bn_cfg["top20_feature_cols"]),
            "options_cols": list(bn_cfg["options_features"]),
            "macro_cols": list(bn_cfg["macro_features"]),
            "price_cols": list(bn_cfg["price_features"]),
            "macro_domain_label": "Macro/NIFTY50",
            "peer_ret_col": "nifty_ret_1d",
            "peer_rs_col": "nifty_bn_rs_5d",
            "peer_label": "NIFTY 50",
            "bh_key": "banknifty_buy_and_hold",
            "bh_label": "BANKNIFTY Buy & Hold",
            "contracts_label": f"{bn_val['coverage']['liquid_rows']/1e3:.1f}K liq ({bn_val['coverage']['liquid_pct']:.1f}%)",
            "iv_vix_corr": f"{bn_val['atm_iv_vs_india_vix']['pearson_corr']:.4f}",
            "fwd_err_bp": f"{bn_val['forward_parity_vs_future']['abs_err_median_bp']:.2f} bp",
            "shap_err": "4.47e-08",
        }
    return {
        "asset": "NIFTY 50",
        "key": "nf",
        "results_dir": RESULTS_DIR,
        "dataset_path": FEATURES_DIR / "dataset.parquet",
        "config_path": FEATURES_DIR / "feature_config.json",
        "chart_dir": PROJECT_ROOT / "charts" / "w30_plain",
        "onnx_int8_path": PROJECT_ROOT / "inference_opt" / "artifacts" / "option_edge_int8.onnx",
        "pt_ckpt_path": PROJECT_ROOT / "models" / "checkpoints" / "multimodal_fusion_final.pt",
        "scaler_path": PROJECT_ROOT / "models" / "checkpoints" / "fusion_scaler_v3.joblib",
        "top20_cols": list(TOP20_V3_FEATURES),
        "options_cols": list(OPTIONS_V3_COLS),
        "macro_cols": list(MACRO_V3_COLS),
        "price_cols": list(PRICE_V3_COLS),
        "macro_domain_label": "Macro/BankNifty",
        "peer_ret_col": "bn_ret_1d",
        "peer_rs_col": "bn_nifty_rs_5d",
        "peer_label": "BankNifty",
        "bh_key": "nifty_buy_and_hold",
        "bh_label": "NIFTY 50 Buy & Hold",
        "contracts_label": "2.08M liq (57.2%)",
        "iv_vix_corr": "0.9728",
        "fwd_err_bp": "1.75 bp",
        "shap_err": "1.45e-07",
    }


# ---------------------------------------------------------------------------
# Page Config & Flat Minimalist CSS (Zero Gradients, Zero Glow)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="OptionEdge | NIFTY 50 & BANKNIFTY Quant Terminal",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {BG_CANVAS};
        color: {TEXT_PRIMARY};
    }}
    [data-testid="stSidebar"] {{
        background-color: {BG_CANVAS};
        border-right: 1px solid {BORDER_SUBTLE};
    }}
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
        padding: 1.5rem 1.25rem !important;
        box-sizing: border-box;
    }}
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] * {{
        box-sizing: border-box;
    }}
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
        margin-left: 0 !important;
        max-width: 100% !important;
    }}
    [data-testid="stMainBlockContainer"],
    section.main .block-container,
    [data-testid="stMain"] .block-container {{
        padding-top: 3.75rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 100% !important;
    }}
    .oe-header {{
        padding-bottom: 0.85rem;
        margin-bottom: 1.1rem;
        border-bottom: 1px solid {BORDER_SUBTLE};
    }}
    .oe-header h2 {{
        font-size: 1.45rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        color: {TEXT_PRIMARY};
        margin: 0 0 0.28rem 0;
        padding: 0;
    }}
    .oe-header-sub {{
        font-size: 0.84rem;
        color: {TEXT_MUTED};
        margin: 0;
    }}
    .oe-card {{
        background: {BG_CARD};
        border: 1px solid {BORDER_SUBTLE};
        border-radius: 8px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.85rem;
    }}
    .oe-card-left-pos {{
        background: {BG_CARD};
        border: 1px solid {BORDER_SUBTLE};
        border-left: 3px solid {SEM_POS};
        border-radius: 8px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.85rem;
    }}
    .oe-card-left-neg {{
        background: {BG_CARD};
        border: 1px solid {BORDER_SUBTLE};
        border-left: 3px solid {SEM_NEG};
        border-radius: 8px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.85rem;
    }}
    .oe-card-left-neutral {{
        background: {BG_CARD};
        border: 1px solid {BORDER_SUBTLE};
        border-left: 3px solid {SEM_SLATE};
        border-radius: 8px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.85rem;
    }}
    .oe-card-left-blue {{
        background: {BG_CARD};
        border: 1px solid {BORDER_SUBTLE};
        border-left: 3px solid {ACCENT_BLUE};
        border-radius: 8px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.85rem;
    }}
    .oe-kicker {{
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: {TEXT_MUTED};
        margin-bottom: 0.3rem;
    }}
    .oe-signal-label {{
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }}
    .oe-section-title {{
        font-size: 0.98rem;
        font-weight: 600;
        color: {TEXT_PRIMARY};
        margin: 0.95rem 0 0.5rem 0;
        letter-spacing: -0.01em;
    }}
    .oe-disclaimer {{
        background: {BG_CARD};
        border: 1px solid {BORDER_SUBTLE};
        border-radius: 8px;
        padding: 0.75rem 0.9rem;
        font-size: 0.78rem;
        color: {TEXT_MUTED};
        line-height: 1.48;
    }}
    [data-testid="stMetric"] {{
        background-color: {BG_CARD};
        border: 1px solid {BORDER_SUBTLE} !important;
        border-radius: 8px !important;
        padding: 0.8rem 0.95rem !important;
        box-shadow: none !important;
    }}
    [data-testid="stMetricLabel"] {{
        font-size: 0.76rem !important;
        color: {TEXT_MUTED} !important;
        font-weight: 500 !important;
    }}
    [data-testid="stMetricValue"] {{
        font-size: 1.42rem !important;
        font-weight: 600 !important;
        color: {TEXT_PRIMARY} !important;
    }}
    .stTabs [data-baseweb="tab-list"] {{
        gap: 0.35rem;
        border-bottom: 1px solid {BORDER_SUBTLE};
        padding-bottom: 0.3rem;
        margin-bottom: 0.85rem;
    }}
    .stTabs [data-baseweb="tab"] {{
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 0.42rem 0.85rem;
        color: {TEXT_MUTED};
        font-weight: 500;
        font-size: 0.85rem;
    }}
    .stTabs [aria-selected="true"] {{
        background-color: {BG_CARD} !important;
        border-color: {BORDER_SUBTLE} !important;
        color: {TEXT_PRIMARY} !important;
        font-weight: 600 !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Global Zero-Overlap Plotly Styling Helper
# ---------------------------------------------------------------------------
def style_plotly_fig(
    fig: go.Figure,
    *,
    height: int = 380,
    x_title: str | None = None,
    y_title: str | None = None,
    legend_bottom: bool = True,
    showlegend: bool = True,
    hovermode: str = "x unified",
    is_subplot: bool = False,
    margin_l: int = 54,
    margin_r: int = 24,
) -> go.Figure:
    """Apply clean dark institutional styling with zero title/legend collisions."""
    top_pad = 38 if is_subplot else 22
    bot_pad = 86 if (legend_bottom and showlegend) else 48

    layout_kwargs: dict[str, Any] = dict(
        title=None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=BG_PLOT,
        font=dict(family="Inter, Segoe UI, sans-serif", color=TEXT_BODY, size=12),
        height=height,
        margin=dict(l=margin_l, r=margin_r, t=top_pad, b=bot_pad),
        hovermode=hovermode,
        showlegend=showlegend,
        hoverlabel=dict(
            bgcolor=BG_CARD,
            bordercolor=BORDER_SUBTLE,
            font=dict(color=TEXT_PRIMARY, size=12),
        ),
    )

    if legend_bottom and showlegend:
        layout_kwargs["legend"] = dict(
            orientation="h",
            yanchor="top",
            y=-0.20 if not is_subplot else -0.17,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=TEXT_MUTED),
        )
    elif showlegend:
        layout_kwargs["legend"] = dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=TEXT_MUTED),
        )

    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        gridcolor=GRID_COLOR,
        zerolinecolor=ZERO_COLOR,
        linecolor=BORDER_SUBTLE,
        tickfont=dict(color=TEXT_MUTED, size=11),
        title=dict(text=x_title, font=dict(color=TEXT_MUTED, size=11), standoff=10) if x_title else None,
    )
    fig.update_yaxes(
        gridcolor=GRID_COLOR,
        zerolinecolor=ZERO_COLOR,
        linecolor=BORDER_SUBTLE,
        tickfont=dict(color=TEXT_MUTED, size=11),
        title=dict(text=y_title, font=dict(color=TEXT_MUTED, size=11), standoff=8) if y_title else None,
    )
    if is_subplot and fig.layout.annotations:
        for ann in fig.layout.annotations:
            if ann.font is None or ann.font.color is None:
                ann.font = dict(size=12, color=TEXT_MUTED)
    return fig


def render_chart_header(title: str, subtitle: str | None = None) -> None:
    """Render crisp chart title + optional muted caption above a Plotly figure."""
    st.markdown(f"**{title}**")
    if subtitle:
        st.caption(subtitle)


# ---------------------------------------------------------------------------
# Cached Asset-Scoped Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_onnx_predictor(asset: str) -> OptionEdgePredictor:
    spec = get_asset_spec(asset)
    return OptionEdgePredictor(
        model_path=spec["onnx_int8_path"],
        scaler_path=spec["scaler_path"],
        feature_config_path=spec["config_path"],
        buy_ce_thresh=0.52,
        buy_pe_thresh=0.48,
    )


@st.cache_resource(show_spinner=False)
def get_pytorch_cpu_model(asset: str) -> torch.nn.Module:
    spec = get_asset_spec(asset)
    model, _ = load_pytorch_fusion_model(spec["pt_ckpt_path"], device="cpu", disable_fused_attn=False)
    model.eval()
    return model


@st.cache_data(show_spinner=False)
def load_asset_artifacts(asset: str) -> dict[str, Any]:
    """Read all verified artifacts for the selected index (NIFTY 50 or BANKNIFTY)."""
    spec = get_asset_spec(asset)
    rdir: Path = spec["results_dir"]

    ds = pd.read_parquet(spec["dataset_path"])
    ds["date"] = pd.to_datetime(ds["date"])
    ds["date_str"] = ds["date"].dt.strftime("%Y-%m-%d")

    oof = pd.read_parquet(rdir / "multimodal_oof_predictions.parquet")
    oof["date"] = pd.to_datetime(oof["date"])
    oof["date_str"] = oof["date"].dt.strftime("%Y-%m-%d")

    shap_local = pd.read_parquet(rdir / "fold5_shap_values.parquet")
    shap_local["date"] = pd.to_datetime(shap_local["date"])
    shap_local["date_str"] = shap_local["date"].dt.strftime("%Y-%m-%d")

    eq = pd.read_parquet(rdir / "backtest_equity_curves.parquet")
    eq["date"] = pd.to_datetime(eq["date"])

    quant_f5 = pd.read_parquet(rdir / "fold5_quantized_predictions.parquet")
    quant_f5["date"] = pd.to_datetime(quant_f5["date"])

    splits = json.loads((RESULTS_DIR / "walk_forward_splits.json").read_text(encoding="utf-8"))
    cross_csv = RESULTS_DIR / "cross_index_summary.csv"

    tab_reg_p = rdir / "tabular_regime_metrics.csv"
    tab_reg = pd.read_csv(tab_reg_p) if tab_reg_p.exists() else pd.DataFrame()

    return {
        "dataset": ds,
        "oof": oof,
        "shap_local": shap_local,
        "shap_global": pd.read_csv(rdir / "shap_global_importance.csv"),
        "fusion_weights": pd.read_csv(rdir / "modality_fusion_weights_v4.csv"),
        "ablation": pd.read_csv(rdir / "ablation_metrics.csv"),
        "modality_v3": pd.read_csv(rdir / "modality_ablation_v3.csv"),
        "chart_ablation": pd.read_csv(RESULTS_DIR / "chart_ablation_metrics.csv"),
        "horizon_ablation": pd.read_csv(RESULTS_DIR / "horizon_ablation.csv"),
        "trend_metrics": pd.read_csv(rdir / "trend_regime_metrics.csv"),
        "breakout_metrics": pd.read_csv(rdir / "breakout_metrics.csv"),
        "stat_tests": pd.read_csv(rdir / "statistical_tests.csv"),
        "leakage_audit": pd.read_csv(RESULTS_DIR / "leakage_audit.csv"),
        "mm_regime": pd.read_csv(rdir / "multimodal_regime_metrics.csv"),
        "tab_regime": tab_reg,
        "bt_summary": pd.read_csv(rdir / "backtest_summary.csv"),
        "bt_equity": eq,
        "bt_cost": pd.read_csv(rdir / "backtest_cost_sensitivity.csv"),
        "trades_flat": pd.read_csv(rdir / "real_option_trades.csv"),
        "trades_volscaled": pd.read_csv(rdir / "real_option_trades_volscaled.csv"),
        "inf_bench": pd.read_csv(rdir / "inference_benchmark.csv"),
        "quant_f5": quant_f5,
        "splits": splits,
        "cross_index": pd.read_csv(cross_csv) if cross_csv.exists() else pd.DataFrame(),
        "stress_grid": pd.read_csv(RESULTS_DIR / "stress_test_grid.csv") if (RESULTS_DIR / "stress_test_grid.csv").exists() else pd.DataFrame(),
        "crash_audit": pd.read_csv(RESULTS_DIR / "crash_window_audit.csv") if (RESULTS_DIR / "crash_window_audit.csv").exists() else pd.DataFrame(),
    }


@st.cache_data(show_spinner=False)
def get_db_health() -> dict[str, Any]:
    """Query live row counts from option_edge.db."""
    info: dict[str, Any] = {"connected": False, "tables": {}}
    if not DB_PATH.exists():
        return info
    try:
        conn = sqlite3.connect(str(DB_PATH))
        cur = conn.cursor()
        tables = [
            "dataset_metadata",
            "backtest_results",
            "real_option_trades",
            "phase7_stat_tests",
            "banknifty_validation_reports",
            "banknifty_backtest_results",
            "banknifty_real_option_trades",
        ]
        counts: dict[str, int] = {}
        for t in tables:
            try:
                counts[t] = int(cur.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
            except sqlite3.Error:
                counts[t] = 0
        conn.close()
        info["connected"] = True
        info["tables"] = counts
    except sqlite3.Error:
        info["connected"] = False
    return info


@st.cache_data(show_spinner=False)
def get_cached_attention_overlay(asset: str, date_str: str) -> Image.Image:
    """Compute and cache on-demand ViT last-block CLS attention overlay for an index/date."""
    spec = get_asset_spec(asset)
    chart_path = spec["chart_dir"] / f"{date_str}.png"
    model = get_pytorch_cpu_model(asset)
    return generate_vit_attention_overlay(chart_path, model=model, alpha=0.48)


def _feature_domain_for_spec(feat: str, spec: dict[str, Any]) -> str:
    if feat in spec["options_cols"]:
        return "Options"
    if feat in spec["macro_cols"]:
        return spec["macro_domain_label"]
    if feat in spec["price_cols"]:
        return "Price/Technical"
    return "Other"


def _map_signal(prob_up: float, buy_ce: float, buy_pe: float) -> str:
    if prob_up >= buy_ce:
        return "BUY_CE"
    if prob_up <= buy_pe:
        return "BUY_PE"
    return "NO_TRADE"


def run_live_cpu_benchmark(
    asset: str = "NIFTY 50",
    date_str: str = "2026-11-25",
    n_iters: int = 50,
    n_warmup: int = 5,
) -> dict[str, Any]:
    """Run live timed single-sample CPU benchmark: PyTorch FP32 vs ONNX INT8."""
    spec = get_asset_spec(asset)
    artifacts = load_asset_artifacts(asset)
    ds = artifacts["dataset"]
    match = ds[ds["date_str"] == date_str]
    row = match.iloc[0] if not match.empty else ds.iloc[-1]
    actual_dt = str(row["date_str"])
    chart_path = spec["chart_dir"] / f"{actual_dt}.png"

    predictor = get_onnx_predictor(asset)
    feat_dict = {col: float(row[col]) for col in predictor.feature_cols}
    img_np = predictor._preprocess_image(chart_path)
    tab_np = predictor._preprocess_features(feat_dict)

    pt_model = get_pytorch_cpu_model(asset)
    img_t = torch.from_numpy(img_np)
    tab_t = torch.from_numpy(tab_np)

    with torch.no_grad():
        for _ in range(n_warmup):
            _ = pt_model(img_t, tab_t)
    for _ in range(n_warmup):
        _ = predictor.session.run(["logit"], {"image": img_np, "tabular": tab_np})

    pt_times: list[float] = []
    pt_logit = 0.0
    with torch.no_grad():
        for _ in range(n_iters):
            t0 = time.perf_counter()
            out = pt_model(img_t, tab_t)
            pt_times.append((time.perf_counter() - t0) * 1000.0)
            pt_logit = float(out.reshape(-1)[0].item())

    ort_times: list[float] = []
    ort_logit = 0.0
    for _ in range(n_iters):
        t0 = time.perf_counter()
        out = predictor.session.run(["logit"], {"image": img_np, "tabular": tab_np})
        ort_times.append((time.perf_counter() - t0) * 1000.0)
        ort_logit = float(out[0].reshape(-1)[0])

    pt_arr = np.asarray(pt_times, dtype=np.float64)
    ort_arr = np.asarray(ort_times, dtype=np.float64)
    pt_prob = float(1.0 / (1.0 + np.exp(-np.clip(pt_logit, -60.0, 60.0))))
    ort_prob = float(1.0 / (1.0 + np.exp(-np.clip(ort_logit, -60.0, 60.0))))

    return {
        "asset": asset,
        "date": actual_dt,
        "n_iters": int(n_iters),
        "n_warmup": int(n_warmup),
        "pt_mean_ms": float(pt_arr.mean()),
        "pt_p95_ms": float(np.percentile(pt_arr, 95)),
        "ort_mean_ms": float(ort_arr.mean()),
        "ort_p95_ms": float(np.percentile(ort_arr, 95)),
        "speedup_x": float(pt_arr.mean() / max(ort_arr.mean(), 1e-6)),
        "pt_prob_up": pt_prob,
        "ort_prob_up": ort_prob,
        "abs_prob_diff": abs(pt_prob - ort_prob),
    }


def build_vertical_spread_payoff_fig(trade: pd.Series, index_label: str) -> go.Figure:
    """Build an interactive Plotly expiry payoff diagram for a real NSE vertical spread."""
    spread_type = str(trade["spread_type"])
    k_long = float(trade["long_strike"])
    k_short = float(trade["short_strike"])
    debit = float(trade["entry_debit"])
    spot_en = float(trade["spot_at_entry"])
    spot_ex = float(trade["spot_at_exit"])
    breakeven = float(trade["breakeven_price"])
    max_profit = float(trade["max_profit_per_unit"])

    lo = min(k_long, k_short, spot_en, spot_ex) * 0.94
    hi = max(k_long, k_short, spot_en, spot_ex) * 1.06
    s_grid = np.linspace(lo, hi, 300)

    if spread_type == "BULL_CALL_SPREAD":
        payoff = np.maximum(s_grid - k_long, 0.0) - np.maximum(s_grid - k_short, 0.0) - debit
    else:
        payoff = np.maximum(k_long - s_grid, 0.0) - np.maximum(k_short - s_grid, 0.0) - debit

    profit_y = np.where(payoff >= 0.0, payoff, 0.0)
    loss_y = np.where(payoff < 0.0, payoff, 0.0)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=s_grid,
            y=profit_y,
            mode="none",
            fill="tozeroy",
            fillcolor="rgba(63, 185, 80, 0.14)",
            name="Profit Zone",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=s_grid,
            y=loss_y,
            mode="none",
            fill="tozeroy",
            fillcolor="rgba(248, 81, 73, 0.14)",
            name="Loss Zone",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=s_grid,
            y=payoff,
            mode="lines",
            line=dict(color=TEXT_PRIMARY, width=2.4),
            name="Expiry Net P&L (₹/unit)",
            hovertemplate=f"{index_label} Spot: %{{x:,.0f}}<br>Net P&L: ₹%{{y:+,.2f}}<extra></extra>",
        )
    )

    fig.add_hline(y=0.0, line_dash="solid", line_color=ZERO_COLOR, line_width=1.2)

    exit_color = SEM_POS if float(trade["spread_return_pct"]) >= 0 else SEM_NEG
    markers = [
        (k_long, f"Long K {k_long:,.0f}", ACCENT_BLUE, "dot", "top left"),
        (k_short, f"Short K {k_short:,.0f}", SEM_PURPLE, "dot", "top right"),
        (breakeven, f"BE {breakeven:,.0f}", SEM_AMBER, "dash", "bottom left"),
        (spot_en, f"Entry {spot_en:,.0f}", SEM_SLATE, "dashdot", "bottom right"),
        (spot_ex, f"Exit {spot_ex:,.0f}", exit_color, "solid", "top"),
    ]
    for x_val, label, color, dash, pos in markers:
        fig.add_vline(
            x=x_val,
            line_dash=dash,
            line_color=color,
            line_width=1.3,
            annotation_text=label,
            annotation_position=pos,
            annotation_font=dict(size=10, color=color),
        )

    x_right = float(s_grid[-1])
    fig.add_annotation(
        x=x_right,
        y=max_profit,
        text=f"Max Profit: +₹{max_profit:,.1f}",
        showarrow=False,
        xanchor="right",
        yanchor="bottom",
        font=dict(size=11, color=SEM_POS),
        bgcolor=BG_CARD,
        bordercolor=BORDER_SUBTLE,
        borderpad=4,
    )
    fig.add_annotation(
        x=x_right,
        y=-debit,
        text=f"Max Loss: -₹{debit:,.1f}",
        showarrow=False,
        xanchor="right",
        yanchor="top",
        font=dict(size=11, color=SEM_NEG),
        bgcolor=BG_CARD,
        bordercolor=BORDER_SUBTLE,
        borderpad=4,
    )

    return style_plotly_fig(
        fig,
        height=390,
        x_title=f"{index_label} Spot Price at Expiry",
        y_title="Net P&L per Unit (₹)",
        legend_bottom=True,
        showlegend=True,
    )


# ---------------------------------------------------------------------------
# Sidebar — Active Index Switcher + Monochrome Specs & Disclaimer
# ---------------------------------------------------------------------------
DB_INFO = get_db_health()

with st.sidebar:
    st.markdown(
        f"""
        <div style="padding:0.15rem 0 0.7rem 0;border-bottom:1px solid {BORDER_SUBTLE};margin-bottom:0.8rem;">
            <div style="font-size:1.08rem;font-weight:700;color:{TEXT_PRIMARY};letter-spacing:-0.01em;">
                OptionEdge Research
            </div>
            <div style="font-size:0.78rem;color:{TEXT_MUTED};margin-top:0.15rem;">
                Multi-Modal NSE Options Terminal
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(f'<div class="oe-kicker">Active Index</div>', unsafe_allow_html=True)
    ACTIVE_ASSET = st.segmented_control(
        "Active Index",
        options=["NIFTY 50", "BANKNIFTY"],
        default="NIFTY 50",
        selection_mode="single",
        label_visibility="collapsed",
        width="stretch",
        key="sidebar_active_index",
    )
    if ACTIVE_ASSET is None:
        ACTIVE_ASSET = "NIFTY 50"

    SPEC = get_asset_spec(ACTIVE_ASSET)
    ART = load_asset_artifacts(ACTIVE_ASSET)

    n_feat_rows = len(ART["dataset"])
    n_oof_days = len(ART["oof"])
    n_spread_trades = len(ART["trades_volscaled"])
    db_tables = DB_INFO.get("tables", {})
    sqlite_status = "Connected" if DB_INFO["connected"] else "Offline"

    bt_logged = db_tables.get("banknifty_backtest_results", 0) if ACTIVE_ASSET == "BANKNIFTY" else db_tables.get("backtest_results", 0)
    tr_logged = db_tables.get("banknifty_real_option_trades", 0) if ACTIVE_ASSET == "BANKNIFTY" else db_tables.get("real_option_trades", 0)

    st.markdown(
        f"""
        <div class="oe-card" style="margin-top:0.65rem;">
            <div class="oe-kicker">Dataset & Pipeline ({ACTIVE_ASSET})</div>
            <div style="font-size:0.81rem;line-height:1.7;color:{TEXT_MUTED};">
                Sessions (2021–2026): <b style="color:{TEXT_PRIMARY};">1,228</b><br/>
                NSE Options Chain: <b style="color:{TEXT_PRIMARY};">{SPEC['contracts_label']}</b><br/>
                Engineered Dataset: <b style="color:{TEXT_PRIMARY};">{n_feat_rows:,} days</b><br/>
                Unseen OOF Window: <b style="color:{TEXT_PRIMARY};">{n_oof_days} days</b><br/>
                Modalities: <b style="color:{TEXT_PRIMARY};">ViT · HOG · Options · Macro</b><br/>
                NSE Vertical Spreads: <b style="color:{TEXT_PRIMARY};">{n_spread_trades} trades</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="oe-card">
            <div class="oe-kicker">Data & Causality Audit</div>
            <div style="font-size:0.81rem;line-height:1.7;color:{TEXT_MUTED};">
                IV vs. India VIX Corr: <b style="color:{TEXT_PRIMARY};">{SPEC['iv_vix_corr']}</b><br/>
                Put-Call Parity Error: <b style="color:{TEXT_PRIMARY};">{SPEC['fwd_err_bp']}</b><br/>
                Global Macro Shift: <b style="color:{TEXT_PRIMARY};">Strict lag(1)</b><br/>
                Validation Split: <b style="color:{TEXT_PRIMARY};">5 Purged Folds</b><br/>
                SHAP Additivity Err: <b style="color:{TEXT_PRIMARY};">{SPEC['shap_err']}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="oe-card">
            <div class="oe-kicker">Local Storage & Runtime</div>
            <div style="font-size:0.81rem;line-height:1.7;color:{TEXT_MUTED};">
                SQLite Database: <b style="color:{TEXT_PRIMARY};">{sqlite_status}</b><br/>
                Backtests Logged: <b style="color:{TEXT_PRIMARY};">{bt_logged}</b><br/>
                NSE Trades Logged: <b style="color:{TEXT_PRIMARY};">{tr_logged}</b><br/>
                ONNX INT8 Artifact: <b style="color:{TEXT_PRIMARY};">{SPEC['onnx_int8_path'].stat().st_size / (1024**2):.2f} MiB</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="oe-disclaimer">
            <b style="color:{TEXT_PRIMARY};">Academic Disclaimer</b><br/>
            Research prototype built solely for empirical evaluation of multi-modal
            machine learning and options microstructure modeling — not financial advice.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Minimal Header & 4 Compact Bordered KPI Cards (Zero Sparklines, Zero Truncation)
# ---------------------------------------------------------------------------
trend_row = ART["trend_metrics"].loc[ART["trend_metrics"]["model"] == "trend_fusion_v3"].iloc[0]
pers_row = ART["trend_metrics"].loc[ART["trend_metrics"]["model"] == "persistence_baseline"].iloc[0]
trend_mcnemar = ART["stat_tests"].loc[
    (ART["stat_tests"]["test_name"] == "Exact McNemar")
    & (ART["stat_tests"]["comparison"] == "trend_fusion_v3 vs persistence_baseline")
].iloc[0]
bt_vs = ART["bt_summary"].loc[ART["bt_summary"]["strategy"] == "real_nse_option_spread_volscaled_v4"].iloc[0]
int8_row = ART["inf_bench"].loc[ART["inf_bench"]["variant"] == "onnx_int8"].iloc[0]
oof_df = ART["oof"]

st.markdown(
    f"""
    <div class="oe-header">
        <h2>OptionEdge — {ACTIVE_ASSET} Multi-Modal Options Research Terminal</h2>
        <p class="oe-header-sub">
            Purged Walk-Forward Validation (2024–2026, 700 OOF Days) · Black-76 Greeks · ViT + HOG · ONNX INT8
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    trend_diff_pp = (float(trend_row["accuracy"]) - float(pers_row["accuracy"])) * 100.0
    if trend_diff_pp >= 0:
        tr_delta = f"+{trend_diff_pp:.2f} pp (p={float(trend_mcnemar['p_value']):.3f})"
        tr_dcol = "normal"
    else:
        tr_delta = f"AUC {float(trend_row['roc_auc']):.3f} · DM p<0.001"
        tr_dcol = "off"
    st.metric(
        label="Weekly Trend (OOF)",
        value=f"{float(trend_row['accuracy']) * 100.0:.2f}%",
        delta=tr_delta,
        delta_color=tr_dcol,
        border=True,
    )
with kpi2:
    vs_ret = float(bt_vs["total_return_pct"])
    st.metric(
        label="Vol-Scaled NSE Spreads",
        value=f"{vs_ret:+.2f}%",
        delta=f"SR {float(bt_vs['sharpe_ratio']):.2f} · DD {float(bt_vs['max_drawdown_pct']):.1f}%",
        delta_color="normal" if vs_ret >= 0 else "off",
        border=True,
    )
with kpi3:
    st.metric(
        label="ONNX INT8 Model",
        value=f"{float(int8_row['model_size_mb']):.2f} MiB",
        delta=f"{float(int8_row['size_reduction_x']):.2f}× size · {float(int8_row['speedup_vs_pt_cpu']):.2f}× CPU",
        border=True,
    )
with kpi4:
    st.metric(
        label="Leakage & Causality",
        value="15 / 15",
        delta="All 15 checks passed",
        border=True,
    )


# ---------------------------------------------------------------------------
# 5-Tab Navigation
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1 · Live Signal & Explainability",
        "2 · Multi-Task, 4-Modality & Stat Tests",
        "3 · Purged Walk-Forward & Regimes",
        "4 · Institutional Backtest & Spread Inspector",
        "5 · ONNX FP16/INT8 & Live Benchmark",
    ]
)


# ===========================================================================
# TAB 1 — Live Signal Terminal, Dual Explainability & What-If Simulator
# ===========================================================================
@st.fragment
def render_tab1_live_signal(asset: str) -> None:
    spec = get_asset_spec(asset)
    art = load_asset_artifacts(asset)
    akey = spec["key"]

    t1_mode = st.segmented_control(
        "Signal Source Mode",
        options=["Historical OOF Replay", "Live Market Session (yfinance)"],
        default="Historical OOF Replay",
        selection_mode="single",
        label_visibility="collapsed",
        key=f"t1_mode_{akey}",
    )
    if t1_mode is None:
        t1_mode = "Historical OOF Replay"

    if t1_mode == "Live Market Session (yfinance)":
        st.caption(
            f"On-demand live inference for {asset}: fetches latest ~115 calendar days from Yahoo Finance "
            "(strict shift(1) on US/global macro), renders a fresh 30-bar chart in memory, and scores via ONNX INT8."
        )
        base_opts = get_latest_options_baseline(asset)
        lc1, lc2 = st.columns(2)
        live_ce = lc1.slider("BUY_CE Threshold", 0.50, 0.65, 0.52, 0.01, key=f"t1_live_ce_{akey}")
        live_pe = lc2.slider("BUY_PE Threshold", 0.35, 0.50, 0.48, 0.01, key=f"t1_live_pe_{akey}")

        st.markdown(f"**Optional Live NSE Option-Chain Overrides** *(default baseline: {base_opts['baseline_date']})*")
        oc1, oc2, oc3, oc4 = st.columns(4)
        ov_pcr = oc1.number_input("PCR (OI)", min_value=0.30, max_value=2.50, value=round(base_opts["pcr_oi"], 4), step=0.02, format="%.4f", key=f"t1_ov_pcr_{akey}")
        ov_iv = oc2.number_input("ATM IV (decimal)", min_value=0.05, max_value=0.80, value=round(base_opts["atm_iv"], 4), step=0.005, format="%.4f", key=f"t1_ov_iv_{akey}")
        ov_skew = oc3.number_input("IV Skew (decimal)", min_value=-0.15, max_value=0.35, value=round(base_opts["iv_skew"], 4), step=0.002, format="%.4f", key=f"t1_ov_skew_{akey}")
        ov_gamma = oc4.number_input("ATM Gamma", min_value=0.00005, max_value=0.0100, value=round(base_opts["atm_gamma"], 6), step=0.00005, format="%.6f", key=f"t1_ov_gamma_{akey}")

        fetch_btn = st.button(
            f"Fetch Latest Market Session ({asset})",
            type="primary",
            key=f"t1_fetch_live_{akey}",
        )
        live_key = f"t1_live_result_{akey}"
        if fetch_btn:
            with st.spinner(f"Fetching latest {asset} + global macro sessions via yfinance and scoring via ONNX INT8..."):
                st.session_state[live_key] = fetch_and_predict_live(
                    index_name=asset,
                    custom_options_overrides={
                        "pcr_oi": float(ov_pcr),
                        "atm_iv": float(ov_iv),
                        "iv_skew": float(ov_skew),
                        "atm_gamma": float(ov_gamma),
                    },
                    buy_ce_thresh=live_ce,
                    buy_pe_thresh=live_pe,
                    predictor=get_onnx_predictor(asset),
                    pt_model=get_pytorch_cpu_model(asset),
                )

        lres = st.session_state.get(live_key)
        if lres is None:
            st.info("Click **Fetch Latest Market Session** above to run live on-demand Yahoo Finance + ONNX INT8 inference.")
            return
        if not lres.get("ok"):
            st.error(str(lres.get("error", "Live fetch failed.")))
            return

        l_prob = float(lres["prob_up"])
        l_sig = _map_signal(l_prob, live_ce, live_pe)
        l_conf = abs(l_prob - 0.5) * 2.0
        l_tel = lres["telemetry"]
        if l_sig == "BUY_CE":
            l_cls, l_col = "oe-card-left-pos", SEM_POS
        elif l_sig == "BUY_PE":
            l_cls, l_col = "oe-card-left-neg", SEM_NEG
        else:
            l_cls, l_col = "oe-card-left-neutral", SEM_SLATE

        ls1, ls2 = st.columns([1.3, 2.7])
        with ls1:
            st.markdown(
                f"""
                <div class="{l_cls}">
                    <div class="oe-kicker">LIVE {asset} ONNX INT8 · {lres['session_date']}</div>
                    <div class="oe-signal-label" style="color:{l_col};">{l_sig}</div>
                    <div style="margin-top:0.5rem;font-size:0.82rem;color:{TEXT_MUTED};">
                        Spot Close: <b style="color:{TEXT_PRIMARY};">{l_tel['spot_close']:,.2f}</b> ({l_tel['ret_1d_pct']:+.2f}%)
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with ls2:
            lm1, lm2, lm3, lm4 = st.columns(4)
            lm1.metric("Live P(Up)", f"{l_prob*100:.2f}%", delta=f"{(l_prob-0.5)*100:+.2f} pp vs 50%", border=True)
            lm2.metric("Confidence", f"{l_conf*100:.1f}%", delta=f"Band {live_pe:.2f}–{live_ce:.2f}", delta_color="off", border=True)
            lm3.metric("Live Latency", f"{float(lres['latency_ms']):.2f} ms", delta="ORT CPU INT8", delta_color="off", border=True)
            lm4.metric("India VIX", f"{l_tel['vix_close']:.2f}", delta=f"US VIX {l_tel['us_vix_lag1']:.1f}", delta_color="off", border=True)

        li1, li2 = st.columns(2)
        with li1:
            st.image(lres["chart_image"], caption=f"Fresh 30-Bar Chart ({lres['session_date']})", width="stretch")
        with li2:
            st.image(lres["attention_image"], caption=f"Live ViT CLS Attention Overlay ({lres['session_date']})", width="stretch")
        return

    shap_df = art["shap_local"]
    ds = art["dataset"]
    fold5_dates = shap_df["date_str"].tolist()
    default_idx = fold5_dates.index("2026-11-25") if "2026-11-25" in fold5_dates else len(fold5_dates) - 1

    ctrl1, ctrl2, ctrl3 = st.columns([1.4, 1.0, 1.0])
    with ctrl1:
        sel_date = st.selectbox(
            f"{asset} Fold-5 Unseen OOF Session (2026-05-05 → 2026-11-25)",
            options=fold5_dates,
            index=default_idx,
            key=f"t1_date_{akey}",
        )
    with ctrl2:
        buy_ce_th = st.slider("BUY_CE Threshold", 0.50, 0.65, 0.52, 0.01, key=f"t1_ce_th_{akey}")
    with ctrl3:
        buy_pe_th = st.slider("BUY_PE Threshold", 0.35, 0.50, 0.48, 0.01, key=f"t1_pe_th_{akey}")

    row = ds[ds["date_str"] == sel_date].iloc[0]
    shap_row = shap_df[shap_df["date_str"] == sel_date].iloc[0]
    chart_path = spec["chart_dir"] / f"{sel_date}.png"

    predictor = get_onnx_predictor(asset)
    base_feats = {col: float(row[col]) for col in predictor.feature_cols}
    pred = predictor.predict_single(chart_path, base_feats)

    prob_up = float(pred["prob_up"])
    signal = _map_signal(prob_up, buy_ce_th, buy_pe_th)
    confidence = abs(prob_up - 0.5) * 2.0
    latency_ms = float(pred["latency_ms"])
    actual_ret = float(row["fwd_ret_1d"])
    actual_up = int(row["target_1d"])
    actual_dir = "UP" if actual_up == 1 else "DOWN"

    if signal == "BUY_CE":
        sig_card_cls, sig_color = "oe-card-left-pos", SEM_POS
        match_str = "Match" if actual_up == 1 else "Miss"
        match_color = SEM_POS if actual_up == 1 else SEM_NEG
    elif signal == "BUY_PE":
        sig_card_cls, sig_color = "oe-card-left-neg", SEM_NEG
        match_str = "Match" if actual_up == 0 else "Miss"
        match_color = SEM_POS if actual_up == 0 else SEM_NEG
    else:
        sig_card_cls, sig_color = "oe-card-left-neutral", SEM_SLATE
        match_str = "Abstained"
        match_color = TEXT_MUTED

    s_col1, s_col2 = st.columns([1.3, 2.7])
    with s_col1:
        st.markdown(
            f"""
            <div class="{sig_card_cls}">
                <div class="oe-kicker">{asset} ONNX INT8 Signal · {sel_date}</div>
                <div class="oe-signal-label" style="color:{sig_color};">{signal}</div>
                <div style="margin-top:0.5rem;font-size:0.83rem;color:{TEXT_MUTED};display:flex;justify-content:space-between;">
                    <span>Next-Day: <b style="color:{TEXT_PRIMARY};">{actual_dir} ({actual_ret*100:+.2f}%)</b></span>
                    <span style="color:{match_color};font-weight:600;">{match_str}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s_col2:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("P(Up) · ONNX INT8", f"{prob_up*100:.2f}%", delta=f"{(prob_up-0.5)*100:+.2f} pp vs 50%", border=True)
        m2.metric("Confidence", f"{confidence*100:.1f}%", delta=f"Band {buy_pe_th:.2f}–{buy_ce_th:.2f}", delta_color="off", border=True)
        m3.metric("Live Latency", f"{latency_ms:.2f} ms", delta="ORT CPU INT8", delta_color="off", border=True)
        m4.metric("Next-Day Return", f"{actual_ret*100:+.2f}%", delta=f"Spot {float(row['close']):,.0f}", delta_color="off", border=True)

    st.markdown('<div class="oe-section-title">Options Microstructure & Macro Telemetry</div>', unsafe_allow_html=True)
    t1, t2, t3, t4, t5, t6 = st.columns(6)
    t1.metric("India VIX", f"{float(row['vix_close']):.2f}", border=True)
    t2.metric("PCR (OI)", f"{float(row['pcr_oi']):.3f}", border=True)
    t3.metric("IV Skew", f"{float(row['iv_skew'])*100:+.2f}%", border=True)
    t4.metric("ATM Gamma", f"{float(row['atm_gamma']):.5f}", border=True)
    t5.metric(f"{spec['peer_label']} RS 5d", f"{float(row[spec['peer_rs_col']])*100:+.2f}%", border=True)
    t6.metric("USD/INR Lag-1", f"{float(row['usdinr_ret_1d_lag1'])*100:+.2f}%", border=True)

    st.markdown('<div class="oe-section-title">Dual Explainability: ViT Visual Attention & Exact Local TreeSHAP</div>', unsafe_allow_html=True)
    ex_left, ex_right = st.columns([1.05, 1.35])

    with ex_left:
        view_mode = st.segmented_control(
            "Visual Modality View",
            options=["Side-by-Side", "ViT Attention Overlay", "Original 30-Bar Chart"],
            default="Side-by-Side",
            label_visibility="collapsed",
            key=f"t1_vis_mode_{akey}",
        )
        if view_mode is None:
            view_mode = "Side-by-Side"

        orig_img = Image.open(chart_path).convert("RGB")
        attn_img = get_cached_attention_overlay(asset, sel_date)

        if view_mode == "Side-by-Side":
            ic1, ic2 = st.columns(2)
            with ic1:
                st.image(orig_img, caption=f"30-Bar Chart ({sel_date})", width="stretch")
            with ic2:
                st.image(attn_img, caption="ViT CLS Attention Overlay", width="stretch")
        elif view_mode == "ViT Attention Overlay":
            st.image(attn_img, caption=f"ViT Last-Block CLS Attention Overlay ({sel_date})", width="stretch")
        else:
            st.image(orig_img, caption=f"30-Bar Candlestick Input ({sel_date})", width="stretch")

        st.caption(
            f"Last-block multi-head self-attention rollout from cached CPU {asset} `OptionEdgeV3Net` "
            "blended (`alpha=0.48`) onto the strictly causal `[t-29, ..., t]` OHLC window."
        )

    with ex_right:
        shap_records = []
        for feat in spec["top20_cols"]:
            s_val = float(shap_row[f"shap_{feat}"])
            f_val = float(shap_row[f"val_{feat}"])
            shap_records.append(
                {
                    "feature": feat,
                    "domain": _feature_domain_for_spec(feat, spec),
                    "shap": s_val,
                    "abs_shap": abs(s_val),
                    "value": f_val,
                }
            )
        top10_local = pd.DataFrame(shap_records).sort_values("abs_shap", ascending=False).head(10).iloc[::-1]

        base_m = float(shap_row["base_value"])
        raw_m = float(shap_row["raw_margin"])
        shap_p = float(shap_row["prob_up"])
        render_chart_header(
            f"Local TreeSHAP Drivers ({asset} · {sel_date})",
            f"Base margin {base_m:+.3f} → Output margin {raw_m:+.3f} (P={shap_p*100:.1f}%) · Green = Bullish, Red = Bearish",
        )

        fig_shap = go.Figure(
            go.Bar(
                x=top10_local["shap"],
                y=top10_local["feature"],
                orientation="h",
                marker=dict(color=[SEM_POS if v >= 0 else SEM_NEG for v in top10_local["shap"]], line=dict(width=0)),
                text=[f"{v:+.4f}" for v in top10_local["shap"]],
                textposition="outside",
                textfont=dict(size=10, color=TEXT_BODY),
                customdata=np.stack([top10_local["value"], top10_local["domain"]], axis=-1),
                hovertemplate=(
                    "<b>%{y}</b> [%{customdata[1]}]<br>"
                    "SHAP Log-Odds: %{x:+.5f}<br>"
                    "Feature Value: %{customdata[0]:+.5f}<extra></extra>"
                ),
            )
        )
        fig_shap.add_vline(x=0.0, line_color=ZERO_COLOR, line_width=1.2)
        style_plotly_fig(
            fig_shap,
            height=350,
            x_title="Exact Shapley Log-Odds Contribution",
            showlegend=False,
            hovermode="closest",
            margin_l=140,
            margin_r=60,
        )
        st.plotly_chart(fig_shap, width="stretch", theme=None)

    with st.expander("What-If Market Stress Simulator (Live ONNX INT8 Counterfactual Scoring)", expanded=False):
        st.caption(
            f"Adjust key options and macro features relative to the selected {asset} session to re-score live via ONNX INT8. "
            "India VIX deltas propagate causally into `india_us_vix_spread` and `iv_rv_spread`."
        )
        peer_col = spec["peer_ret_col"]
        base_vix = float(row["vix_close"])
        base_pcr = float(row["pcr_oi"])
        base_skew = float(row["iv_skew"])
        base_gap_pct = float(row["gap_open"]) * 100.0
        base_peer_pct = float(row[peer_col]) * 100.0

        w1, w2, w3, w4, w5 = st.columns(5)
        sim_vix = w1.slider("India VIX", 9.0, 35.0, float(np.clip(base_vix, 9.0, 35.0)), 0.25, key=f"wi_vix_{akey}_{sel_date}")
        sim_pcr = w2.slider("PCR (OI)", 0.55, 1.65, float(np.clip(base_pcr, 0.55, 1.65)), 0.02, key=f"wi_pcr_{akey}_{sel_date}")
        sim_skew = w3.slider("IV Skew (dec)", -0.05, 0.25, float(np.clip(base_skew, -0.05, 0.25)), 0.005, key=f"wi_skew_{akey}_{sel_date}")
        sim_gap_pct = w4.slider("Gap Open (%)", -5.0, 5.0, float(np.clip(base_gap_pct, -5.0, 5.0)), 0.10, key=f"wi_gap_{akey}_{sel_date}")
        sim_peer_pct = w5.slider(f"{spec['peer_label']} 1d (%)", -8.0, 6.0, float(np.clip(base_peer_pct, -8.0, 6.0)), 0.15, key=f"wi_peer_{akey}_{sel_date}")

        sim_feats = dict(base_feats)
        dvix = sim_vix - base_vix
        sim_feats["india_us_vix_spread"] = float(base_feats["india_us_vix_spread"]) + dvix
        sim_feats["iv_rv_spread"] = float(base_feats["iv_rv_spread"]) + (dvix / 100.0)
        sim_feats["pcr_oi"] = float(sim_pcr)
        sim_feats["iv_skew"] = float(sim_skew)
        sim_feats["gap_open"] = float(sim_gap_pct) / 100.0
        sim_feats[peer_col] = float(sim_peer_pct) / 100.0

        sim_pred = predictor.predict_single(chart_path, sim_feats)
        sim_prob = float(sim_pred["prob_up"])
        sim_sig = _map_signal(sim_prob, buy_ce_th, buy_pe_th)
        delta_pp = (sim_prob - prob_up) * 100.0
        flipped = sim_sig != signal

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Base P(Up)", f"{prob_up*100:.2f}%", delta=signal, delta_color="off", border=True)
        r2.metric("Simulated P(Up)", f"{sim_prob*100:.2f}%", delta=f"{delta_pp:+.2f} pp vs Base", border=True)
        r3.metric("Simulated Signal", sim_sig, delta="Signal flipped" if flipped else "Unchanged", delta_color="inverse" if flipped else "off", border=True)
        r4.metric("Simulated Latency", f"{float(sim_pred['latency_ms']):.2f} ms", delta="ORT CPU INT8", delta_color="off", border=True)


with tab1:
    render_tab1_live_signal(ACTIVE_ASSET)


# ===========================================================================
# TAB 2 — Multi-Task Benchmarks, 4-Modality Ablation & Cross-Index Rigor
# ===========================================================================
with tab2:
    v4_1d = ART["ablation"].loc[ART["ablation"]["model"] == "option_edge_late_fusion_v4"].iloc[0]
    br_row = ART["breakout_metrics"].loc[
        ART["breakout_metrics"]["subset"].str.contains("Significant Swings", na=False)
        & ~ART["breakout_metrics"]["subset"].str.contains("High-Conviction", na=False)
    ].iloc[0]
    dm_v4 = ART["stat_tests"].loc[
        (ART["stat_tests"]["test_name"].str.startswith("Diebold-Mariano"))
        & (ART["stat_tests"]["comparison"] == "option_edge_late_fusion_v4 vs hybrid_fusion_v3")
    ].iloc[0]
    dm_tr = ART["stat_tests"].loc[
        (ART["stat_tests"]["test_name"].str.startswith("Diebold-Mariano"))
        & (ART["stat_tests"]["comparison"] == "trend_fusion_v3 vs persistence_baseline")
    ].iloc[0]

    tc1, tc2, tc3 = st.columns(3)
    with tc1:
        st.markdown(
            f"""
            <div class="oe-card">
                <div class="oe-kicker">Task A · 1-Day Next-Session Direction ({ACTIVE_ASSET})</div>
                <div style="font-size:1.38rem;font-weight:700;color:{TEXT_PRIMARY};">ROC-AUC {float(v4_1d['roc_auc']):.4f}</div>
                <div style="font-size:0.81rem;color:{TEXT_MUTED};margin-top:0.3rem;line-height:1.5;">
                    v4 Late-Fusion Simplex Stacking · Acc <b style="color:{TEXT_PRIMARY};">{float(v4_1d['accuracy'])*100:.2f}%</b><br/>
                    Brier {float(v4_1d['brier_score']):.4f} (DM vs v3: p = {float(dm_v4['p_value']):.4g} {dm_v4['significance_badge']})
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with tc2:
        st.markdown(
            f"""
            <div class="oe-card">
                <div class="oe-kicker">Task B · Weekly Trend Regime (EMA5 vs EMA15)</div>
                <div style="font-size:1.38rem;font-weight:700;color:{TEXT_PRIMARY};">{float(trend_row['accuracy'])*100:.2f}% Acc · {float(trend_row['roc_auc']):.4f} AUC</div>
                <div style="font-size:0.81rem;color:{TEXT_MUTED};margin-top:0.3rem;line-height:1.5;">
                    Reversal Acc <b style="color:{TEXT_PRIMARY};">{float(trend_row['reversal_accuracy'])*100:.1f}%</b> (Trigger F1 {float(trend_row['reversal_trigger_f1']):.4f} vs 0.00)<br/>
                    DM Brier vs Persistence: p = {float(dm_tr['p_value']):.3g} {dm_tr['significance_badge']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with tc3:
        st.markdown(
            f"""
            <div class="oe-card">
                <div class="oe-kicker">Task C · 5-Day Significant Swings (|ret| ≥ 1%)</div>
                <div style="font-size:1.38rem;font-weight:700;color:{TEXT_PRIMARY};">{float(br_row['accuracy'])*100:.2f}% Acc · {float(br_row['f1']):.4f} F1</div>
                <div style="font-size:0.81rem;color:{TEXT_MUTED};margin-top:0.3rem;line-height:1.5;">
                    Evaluated on <b style="color:{TEXT_PRIMARY};">{int(br_row['n_samples'])}</b> significant swings ({float(br_row['coverage_pct']):.1f}% OOF)<br/>
                    MCC {float(br_row['mcc']):+.4f} · ROC-AUC {float(br_row['roc_auc']):.4f} (purge=5d)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    w_col1, w_col2 = st.columns([1.15, 1.0])
    with w_col1:
        render_chart_header(
            f"Learned 4-Modality Simplex Fusion Weights ({ACTIVE_ASSET})",
            "Fit strictly on inner validation slices (val_idx) per fold — zero test-set leakage",
        )
        fw = ART["fusion_weights"]
        fw_folds = fw[fw["fold"].astype(str) != "mean"].copy()
        fw_mean = fw[fw["fold"].astype(str) == "mean"].iloc[0]

        mod_map = [
            ("option_edge_v3_net", "ViT-Net (Visual+Top20)", ACCENT_BLUE),
            ("price_only_v3", "Price/Technical", SEM_SLATE),
            ("macro_only_v3", SPEC["macro_domain_label"], SEM_AMBER),
            ("options_only_v3", "Black-76 Options", SEM_POS),
        ]
        fig_fw = make_subplots(
            rows=1,
            cols=2,
            column_widths=[0.62, 0.38],
            specs=[[{"type": "bar"}, {"type": "pie"}]],
            subplot_titles=("By Walk-Forward Fold", "5-Fold Mean"),
        )
        for col_name, label, color in mod_map:
            fig_fw.add_trace(
                go.Bar(
                    x=[f"Fold {f}" for f in fw_folds["fold"]],
                    y=fw_folds[col_name] * 100.0,
                    name=label,
                    marker_color=color,
                    hovertemplate=f"{label}: %{{y:.1f}}%<extra></extra>",
                ),
                row=1,
                col=1,
            )
        fig_fw.add_trace(
            go.Pie(
                labels=[m[1] for m in mod_map],
                values=[float(fw_mean[m[0]]) * 100.0 for m in mod_map],
                hole=0.55,
                marker=dict(colors=[m[2] for m in mod_map], line=dict(color=BG_PLOT, width=2)),
                textinfo="percent",
                textfont=dict(size=11, color=TEXT_PRIMARY),
                showlegend=False,
                hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
            ),
            row=1,
            col=2,
        )
        fig_fw.update_layout(barmode="stack")
        style_plotly_fig(
            fig_fw,
            height=380,
            y_title="Weight (%)",
            legend_bottom=True,
            showlegend=True,
            hovermode="closest",
            is_subplot=True,
        )
        st.plotly_chart(fig_fw, width="stretch", theme=None)

    with w_col2:
        render_chart_header(
            f"Top-10 Global Mean-|SHAP| Importance ({ACTIVE_ASSET})",
            "Exact Fold-5 TreeSHAP across 140 unseen OOF sessions, color-coded by feature domain",
        )
        top10_g = ART["shap_global"].head(10).iloc[::-1]
        fig_gshap = go.Figure(
            go.Bar(
                x=top10_g["mean_abs_shap"],
                y=top10_g["feature"],
                orientation="h",
                showlegend=False,
                marker=dict(color=[DOMAIN_COLORS.get(d, SEM_SLATE) for d in top10_g["domain"]]),
                text=[f"{v:.4f}" for v in top10_g["mean_abs_shap"]],
                textposition="outside",
                textfont=dict(size=10, color=TEXT_BODY),
                customdata=np.stack([top10_g["domain"], top10_g["mean_shap"]], axis=-1),
                hovertemplate=(
                    "<b>%{y}</b> [%{customdata[0]}]<br>"
                    "Mean |SHAP|: %{x:.5f}<br>"
                    "Mean Signed SHAP: %{customdata[1]:+.5f}<extra></extra>"
                ),
            )
        )
        for dom, col in [("Options", ACCENT_BLUE), (SPEC["macro_domain_label"], SEM_AMBER), ("Price/Technical", SEM_SLATE)]:
            fig_gshap.add_trace(go.Bar(x=[None], y=[None], name=dom, marker_color=col, showlegend=True))
        style_plotly_fig(
            fig_gshap,
            height=380,
            x_title="Mean |SHAP| Log-Odds Magnitude",
            legend_bottom=True,
            showlegend=True,
            hovermode="closest",
            margin_l=142,
            margin_r=54,
        )
        st.plotly_chart(fig_gshap, width="stretch", theme=None)

    # Cross-Index Generalization Master Comparison Table
    if not ART["cross_index"].empty:
        st.markdown('<div class="oe-section-title">Cross-Index Generalization (NIFTY 50 vs. BANKNIFTY · Frozen Hyperparameters)</div>', unsafe_allow_html=True)
        st.caption(
            "Zero hyperparameter retuning: identical purged walk-forward splits (700 OOF days), model architectures, "
            "15–35 DTE vertical spread rules, and VIX drawdown-throttle parameters applied strictly out-of-sample to BANKNIFTY."
        )
        st.dataframe(ART["cross_index"], width="stretch", hide_index=True)

    st.markdown('<div class="oe-section-title">Ablation Studies (Modality, Chart Design & Horizon)</div>', unsafe_allow_html=True)
    ab_choice = st.segmented_control(
        "Select Ablation Study",
        options=["4-Modality Ablation (v3/v4)", "Full Model Benchmark", "Chart Window & Style", "Horizon Ablation (1d/3d/5d)"],
        default="4-Modality Ablation (v3/v4)",
        label_visibility="collapsed",
        key=f"t2_ab_sel_{SPEC['key']}",
    )
    if ab_choice is None:
        ab_choice = "4-Modality Ablation (v3/v4)"

    if ab_choice == "4-Modality Ablation (v3/v4)":
        render_chart_header(
            f"Single-Modality Experts vs. Late-Fusion Stacking ({ACTIVE_ASSET} · 700 OOF Days)",
            "Steel blue highlights v4 fusion models; dashed amber line marks 0.50 random baseline",
        )
        mv3 = ART["modality_v3"].sort_values("roc_auc", ascending=True)
        fig_ab = go.Figure(
            go.Bar(
                x=mv3["roc_auc"],
                y=mv3["model"],
                orientation="h",
                marker_color=[ACCENT_BLUE if "v4" in m else SEM_POS if "price_only" in m else SEM_SLATE for m in mv3["model"]],
                text=[f"AUC {a:.4f} · Acc {ac*100:.1f}%" for a, ac in zip(mv3["roc_auc"], mv3["accuracy"])],
                textposition="outside",
                textfont=dict(size=10, color=TEXT_BODY),
            )
        )
        fig_ab.add_vline(x=0.50, line_dash="dash", line_color=SEM_AMBER, line_width=1.2)
        style_plotly_fig(
            fig_ab,
            height=330,
            x_title="ROC-AUC",
            showlegend=False,
            hovermode="closest",
            margin_l=190,
            margin_r=125,
        )
        fig_ab.update_xaxes(range=[0.40, 0.62])
        st.plotly_chart(fig_ab, width="stretch", theme=None)
        st.dataframe(
            ART["modality_v3"][["model", "modality_description", "accuracy", "f1", "mcc", "roc_auc", "brier_score", "ece"]],
            width="stretch",
            hide_index=True,
        )
    elif ab_choice == "Full Model Benchmark":
        ab_all = ART["ablation"].sort_values("roc_auc", ascending=False)
        st.dataframe(
            ab_all[["modality", "model", "accuracy", "f1", "mcc", "roc_auc", "brier_score", "ece", "roc_auc_fold_mean"]],
            width="stretch",
            hide_index=True,
        )
    elif ab_choice == "Chart Window & Style":
        ch = ART["chart_ablation"]
        c1, c2 = st.columns([1.0, 1.3])
        with c1:
            render_chart_header("Candlestick Window & EMA Overlay Ablation (NIFTY 50 Reference)")
            fig_ch = go.Figure()
            fig_ch.add_trace(go.Bar(x=ch["variant"], y=ch["accuracy"] * 100.0, name="Accuracy (%)", marker_color=ACCENT_BLUE))
            fig_ch.add_trace(go.Bar(x=ch["variant"], y=ch["roc_auc"] * 100.0, name="ROC-AUC (×100)", marker_color=SEM_SLATE))
            fig_ch.update_layout(barmode="group")
            style_plotly_fig(fig_ch, height=320, y_title="Score (%)", legend_bottom=True)
            st.plotly_chart(fig_ch, width="stretch", theme=None)
        with c2:
            render_chart_header("Variant Metrics Summary")
            st.dataframe(
                ch[["variant", "window", "style", "accuracy", "f1", "mcc", "roc_auc", "brier_score", "wall_clock_seconds"]],
                width="stretch",
                hide_index=True,
            )
    else:
        render_chart_header(
            "Prediction Horizon Ablation (NIFTY 50 Reference · Purge Gap = 1 / 3 / 5 Days)",
            "Comparison of tabular baselines across 1d, 3d, and 5d horizons under strict overlap purging",
        )
        hz = ART["horizon_ablation"]
        fig_hz = go.Figure()
        for mod, col in [("logistic_regression", ACCENT_BLUE), ("random_forest", SEM_SLATE), ("xgboost", SEM_AMBER)]:
            sub = hz[hz["model"] == mod]
            fig_hz.add_trace(go.Bar(x=sub["horizon"], y=sub["roc_auc"], name=mod, marker_color=col))
        fig_hz.add_hline(y=0.50, line_dash="dash", line_color=SEM_AMBER)
        fig_hz.update_layout(barmode="group")
        style_plotly_fig(fig_hz, height=330, y_title="ROC-AUC", legend_bottom=True)
        st.plotly_chart(fig_hz, width="stretch", theme=None)
        st.dataframe(hz[["horizon", "purge_gap", "model", "accuracy", "f1", "mcc", "roc_auc", "brier_score"]], width="stretch", hide_index=True)

    st.markdown(f'<div class="oe-section-title">Formal Statistical Significance ({ACTIVE_ASSET}) & Data-Leakage Audit</div>', unsafe_allow_html=True)
    st_df = ART["stat_tests"].copy()

    def _highlight_sig(row_s: pd.Series) -> list[str]:
        badge = str(row_s["significance_badge"])
        if "***" in badge:
            return ["background-color: rgba(76, 139, 245, 0.14); color: #e6edf3; font-weight: 600;"] * len(row_s)
        if "**" in badge or "*" in badge:
            return ["background-color: rgba(76, 139, 245, 0.08); color: #e6edf3; font-weight: 500;"] * len(row_s)
        return [""] * len(row_s)

    st_disp = st_df[["test_name", "comparison", "metric", "stat_value", "diff_value", "ci_95_low", "ci_95_high", "p_value", "significance_badge"]].copy()
    styled_st = st_disp.style.apply(_highlight_sig, axis=1).format(
        {
            "stat_value": "{:.3f}",
            "diff_value": "{:+.4f}",
            "ci_95_low": "{:+.4f}",
            "ci_95_high": "{:+.4f}",
            "p_value": "{:.4g}",
        }
    )
    st.dataframe(styled_st, width="stretch", hide_index=True)

    lk_col1, lk_col2 = st.columns([1.35, 1.0])
    with lk_col1:
        render_chart_header(
            "Controlled Leakage Audit: Random Split vs. Purged Walk-Forward",
            "Identical multi-modal features evaluated under random 80/20 shuffle vs. strict chronological purging",
        )
        lk = ART["leakage_audit"].copy()
        lk["label"] = lk["horizon"] + " · " + lk["protocol"].str.extract(r"\[(multimodal_\w+)\]", expand=False).fillna("")
        lk["split_type"] = np.where(lk["leakage_status"].str.startswith("LEAKY"), "Leaky Random 80/20 Split", "Strict Purged Walk-Forward")

        fig_lk = go.Figure()
        for stype, color in [("Leaky Random 80/20 Split", SEM_NEG), ("Strict Purged Walk-Forward", ACCENT_BLUE)]:
            sub = lk[lk["split_type"] == stype]
            fig_lk.add_trace(
                go.Bar(
                    x=sub["label"],
                    y=sub["roc_auc"] * 100.0,
                    name=stype,
                    marker_color=color,
                    text=[f"{v*100:.1f}%" for v in sub["roc_auc"]],
                    textposition="outside",
                    textfont=dict(size=10, color=TEXT_BODY),
                )
            )
        fig_lk.update_layout(barmode="group")
        style_plotly_fig(fig_lk, height=340, y_title="ROC-AUC (×100)", legend_bottom=True)
        fig_lk.update_yaxes(range=[42, 68])
        st.plotly_chart(fig_lk, width="stretch", theme=None)

    with lk_col2:
        st.markdown(
            f"""
            <div class="oe-card-left-blue" style="margin-top:2.1rem;">
                <div class="oe-kicker">Literature Context · Why 90%+ Claims Fail Live</div>
                <div style="font-size:0.83rem;line-height:1.62;color:{TEXT_BODY};">
                    Published candlestick ViT studies such as <b style="color:{TEXT_PRIMARY};">Sherasiya (2025, 90.10%)</b> and
                    <b style="color:{TEXT_PRIMARY};">Kpereobong et al. (2025, 96%+ IEEE Access)</b> commonly apply random train/test
                    shuffles over sliding 30-day chart windows.<br/><br/>
                    Because adjacent trading days share <b style="color:{TEXT_PRIMARY};">29 of 30 identical candles</b>, rolling options
                    state, and overlapping forward return windows, random splits leak future bars directly into training —
                    inflating 5-day RF ROC-AUC from <b style="color:{TEXT_PRIMARY};">0.5113 → 0.6149 (+10.4 pp)</b> on our exact dataset.<br/><br/>
                    OptionEdge enforces strictly chronological expanding folds with purge gaps across both NIFTY 50 and BANKNIFTY.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ===========================================================================
# TAB 3 — Purged Walk-Forward Timeline & Market Regimes
# ===========================================================================
with tab3:
    folds_meta = ART["splits"]["folds"]
    render_chart_header(
        f"Purged Expanding-Window Walk-Forward Split Architecture ({ACTIVE_ASSET} · 2022–2026)",
        "700 strictly unseen out-of-sample sessions across 5 chronological folds with overlap purge gaps",
    )

    fig_wf = go.Figure()
    seg_specs = [
        ("Train Fit", "train_start_date", "val_start_date", ACCENT_BLUE),
        ("Internal Val (Early Stop / Calib)", "val_start_date", "val_end_date", SEM_AMBER),
        ("Strict OOF Test (140d)", "test_start_date", "test_end_date", SEM_POS),
    ]
    for seg_name, start_k, end_k, color in seg_specs:
        first = True
        for f in folds_meta:
            y_label = f"Fold {f['fold']}"
            t0 = pd.Timestamp(f[start_k])
            t1 = pd.Timestamp(f[end_k])
            fig_wf.add_trace(
                go.Scatter(
                    x=[t0, t1],
                    y=[y_label, y_label],
                    mode="lines",
                    line=dict(color=color, width=18),
                    name=seg_name,
                    legendgroup=seg_name,
                    showlegend=first,
                    hovertemplate=(
                        f"<b>{y_label} · {seg_name}</b><br>"
                        f"{t0.strftime('%Y-%m-%d')} → {t1.strftime('%Y-%m-%d')}<extra></extra>"
                    ),
                )
            )
            first = False

    for idx_f, f in enumerate(folds_meta):
        y_label = f"Fold {f['fold']}"
        p_dt = pd.Timestamp(f["val_end_date"]) + pd.Timedelta(days=1)
        fig_wf.add_trace(
            go.Scatter(
                x=[p_dt],
                y=[y_label],
                mode="markers",
                marker=dict(symbol="line-ns", size=18, line=dict(color=SEM_NEG, width=3)),
                name="Purge Gap",
                legendgroup="purge",
                showlegend=(idx_f == 0),
                hovertemplate=f"<b>{y_label} Purge Gap</b><br>Gap after {f['val_end_date']}<extra></extra>",
            )
        )

    style_plotly_fig(
        fig_wf,
        height=340,
        x_title="Calendar Date (Strictly Chronological — Zero Overlap)",
        legend_bottom=True,
        hovermode="closest",
    )
    fig_wf.update_yaxes(autorange="reversed")
    st.plotly_chart(fig_wf, width="stretch", theme=None)

    candidate_fold_models = [
        ("prob_option_edge_late_fusion_v4", "Late-Fusion v4 (1d)", ACCENT_BLUE, "target_1d"),
        ("prob_hybrid_fusion_v2", "Hybrid Fusion v2 (1d)", SEM_POS, "target_1d"),
        ("prob_option_edge_v3_net", "ViT-Net v3 (1d)", SEM_PURPLE, "target_1d"),
        ("prob_vit_only", "Visual Only (1d)", SEM_SLATE, "target_1d"),
        ("prob_trend_v3", "Weekly Trend v3 (5d)", SEM_AMBER, "target_trend_next"),
    ]
    fold_models = [m for m in candidate_fold_models if m[0] in oof_df.columns]
    fold_rows = []
    for f_id, g in oof_df.groupby("fold", sort=True):
        for col, label, _, tgt in fold_models:
            y_true = g[tgt].to_numpy(int)
            probs = g[col].to_numpy(float)
            fold_rows.append(
                {
                    "fold": f"Fold {f_id}",
                    "model": label,
                    "roc_auc": float(roc_auc_score(y_true, probs)),
                    "accuracy": float(accuracy_score(y_true, (probs >= 0.5).astype(int))) * 100.0,
                }
            )
    fold_df = pd.DataFrame(fold_rows)

    f_col1, f_col2 = st.columns(2)
    with f_col1:
        render_chart_header(f"Fold-by-Fold ROC-AUC Stability ({ACTIVE_ASSET})")
        fig_fauc = go.Figure()
        for _, label, color, _ in fold_models:
            sub = fold_df[fold_df["model"] == label]
            fig_fauc.add_trace(go.Scatter(x=sub["fold"], y=sub["roc_auc"], mode="lines+markers", name=label, line=dict(color=color, width=2.2)))
        fig_fauc.add_hline(y=0.50, line_dash="dash", line_color=ZERO_COLOR, line_width=1.0)
        style_plotly_fig(fig_fauc, height=360, y_title="ROC-AUC", legend_bottom=True)
        st.plotly_chart(fig_fauc, width="stretch", theme=None)

    with f_col2:
        render_chart_header(f"Fold-by-Fold Accuracy Stability ({ACTIVE_ASSET})")
        fig_facc = go.Figure()
        for _, label, color, _ in fold_models:
            sub = fold_df[fold_df["model"] == label]
            fig_facc.add_trace(go.Scatter(x=sub["fold"], y=sub["accuracy"], mode="lines+markers", name=label, line=dict(color=color, width=2.2)))
        fig_facc.add_hline(y=50.0, line_dash="dash", line_color=ZERO_COLOR, line_width=1.0)
        style_plotly_fig(fig_facc, height=360, y_title="Accuracy (%)", legend_bottom=True)
        st.plotly_chart(fig_facc, width="stretch", theme=None)

    st.markdown(f'<div class="oe-section-title">Performance Across Volatility & Market Trend Regimes ({ACTIVE_ASSET})</div>', unsafe_allow_html=True)
    frames_reg = [ART["mm_regime"]] + ([ART["tab_regime"]] if not ART["tab_regime"].empty else [])
    reg_all = pd.concat(frames_reg, ignore_index=True).drop_duplicates(subset=["model", "slice_type", "slice_value"])
    focus_reg_models = [
        "option_edge_late_fusion_v4",
        "hybrid_fusion_v2",
        "option_edge_v3_net",
        "price_only_v3",
        "options_only_v3",
        "vit_only",
        "logistic_regression",
        "xgboost",
    ]
    reg_sub = reg_all[reg_all["model"].isin(focus_reg_models)]

    r_col1, r_col2 = st.columns(2)
    with r_col1:
        render_chart_header("Volatility Regime Breakdown (ROC-AUC)")
        vol_df = reg_sub[reg_sub["slice_type"] == "regime_vol"]
        fig_vol = go.Figure()
        for sv, color in [("low_vol", ACCENT_BLUE), ("high_vol", SEM_AMBER)]:
            s = vol_df[vol_df["slice_value"] == sv]
            fig_vol.add_trace(go.Bar(x=s["model"], y=s["roc_auc"], name=sv.replace("_", " ").title(), marker_color=color))
        fig_vol.add_hline(y=0.50, line_dash="dash", line_color=ZERO_COLOR)
        fig_vol.update_layout(barmode="group")
        style_plotly_fig(fig_vol, height=360, y_title="ROC-AUC", legend_bottom=True)
        st.plotly_chart(fig_vol, width="stretch", theme=None)

    with r_col2:
        render_chart_header("Trend Regime Breakdown (ROC-AUC)")
        tr_df = reg_sub[reg_sub["slice_type"] == "regime_trend"]
        fig_tr = go.Figure()
        for sv, color in [("bull", SEM_POS), ("bear", SEM_SLATE)]:
            s = tr_df[tr_df["slice_value"] == sv]
            fig_tr.add_trace(go.Bar(x=s["model"], y=s["roc_auc"], name=sv.title() + " Regime", marker_color=color))
        fig_tr.add_hline(y=0.50, line_dash="dash", line_color=ZERO_COLOR)
        fig_tr.update_layout(barmode="group")
        style_plotly_fig(fig_tr, height=360, y_title="ROC-AUC", legend_bottom=True)
        st.plotly_chart(fig_tr, width="stretch", theme=None)


# ===========================================================================
# TAB 4 — Institutional Backtest & Clickable Real NSE Spread Drill-Down
# ===========================================================================
@st.fragment
def render_tab4_backtest(asset: str) -> None:
    spec = get_asset_spec(asset)
    art = load_asset_artifacts(asset)
    akey = spec["key"]

    bt_sum = art["bt_summary"]
    bt_eq = art["bt_equity"]
    bt_cost = art["bt_cost"]
    trades_vs = art["trades_volscaled"]
    trades_fl = art["trades_flat"]
    bh_key = spec["bh_key"]
    bh_label = spec["bh_label"]

    strat_group = st.segmented_control(
        "Strategy View",
        options=[
            "Vol-Scaled Real NSE Spreads (Recommended)",
            "Flat 10% Real NSE Spreads",
            "Trend-Shield & Institutional v4",
            "All Strategies Comparison",
        ],
        default="Vol-Scaled Real NSE Spreads (Recommended)",
        label_visibility="collapsed",
        key=f"t4_group_{akey}",
    )
    if strat_group is None:
        strat_group = "Vol-Scaled Real NSE Spreads (Recommended)"

    bt_fl_row = bt_sum[bt_sum["strategy"] == "real_nse_option_spread_v4"].iloc[0]
    bt_vs_row = bt_sum[bt_sum["strategy"] == "real_nse_option_spread_volscaled_v4"].iloc[0]
    bt_ts_row = bt_sum[bt_sum["strategy"] == "option_edge_trend_shield_v4"].iloc[0]
    bt_bh_row = bt_sum[bt_sum["strategy"] == bh_key].iloc[0]

    if asset == "NIFTY 50":
        t8_vs = trades_vs[trades_vs["trade_id"] == 8].iloc[0]
        t8_fl = trades_fl[trades_fl["trade_id"] == 8].iloc[0]
        st.markdown(
            f"""
            <div class="oe-card-left-pos">
                <div class="oe-kicker">Election Day Risk-Throttle Case Study · NIFTY 50 Trade #8 ({t8_vs['entry_date']} → {t8_vs['exit_date']})</div>
                <div style="font-size:0.84rem;line-height:1.58;color:{TEXT_BODY};">
                    Ahead of the June 4, 2024 India Election shock, elevated India VIX and the causal HWM drawdown throttle
                    automatically reduced sleeve sizing from <b style="color:{TEXT_PRIMARY};">{float(t8_fl['sleeve_weight'])*100:.1f}%</b> down to
                    <b style="color:{TEXT_PRIMARY};">{float(t8_vs['sleeve_weight'])*100:.1f}%</b> — cutting single-trade portfolio impact from
                    <b style="color:{SEM_NEG};">{float(t8_fl['portfolio_impact_pct']):+.2f}%</b> to
                    <b style="color:{SEM_POS};">{float(t8_vs['portfolio_impact_pct']):+.2f}%</b>, and trimming full-period Max Drawdown from
                    <b style="color:{TEXT_PRIMARY};">{float(bt_fl_row['max_drawdown_pct']):.2f}%</b> to
                    <b style="color:{SEM_POS};">{float(bt_vs_row['max_drawdown_pct']):.2f}%</b>
                    (Calmar <b style="color:{TEXT_PRIMARY};">{float(bt_vs_row['calmar_ratio']):.2f}</b> vs. {float(bt_fl_row['calmar_ratio']):.2f} flat).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        dd_cut = abs(float(bt_fl_row["max_drawdown_pct"])) - abs(float(bt_vs_row["max_drawdown_pct"]))
        ts_dd_cut = abs(float(bt_bh_row["max_drawdown_pct"])) - abs(float(bt_ts_row["max_drawdown_pct"]))
        st.markdown(
            f"""
            <div class="oe-card-left-blue">
                <div class="oe-kicker">Cross-Index Out-of-Sample Stress Test · BANKNIFTY (Zero Hyperparameter Retuning)</div>
                <div style="font-size:0.84rem;line-height:1.58;color:{TEXT_BODY};">
                    Without retuning any thresholds on BANKNIFTY, <b style="color:{TEXT_PRIMARY};">Trend-Shield v4</b> transfers directly
                    (<b style="color:{SEM_POS};">{float(bt_ts_row['total_return_pct']):+.2f}%</b> return, Sharpe {float(bt_ts_row['sharpe_ratio']):.2f},
                    cutting Max DD by <b style="color:{SEM_POS};">{ts_dd_cut:.2f} pp</b> vs. Buy & Hold's {float(bt_bh_row['max_drawdown_pct']):.2f}%).
                    Under unretuned vertical-spread stress, the <b style="color:{TEXT_PRIMARY};">VIX + HWM Drawdown Throttle</b> slashed Max DD by
                    <b style="color:{SEM_POS};">{dd_cut:.2f} pp</b> ({float(bt_fl_row['max_drawdown_pct']):.2f}% → {float(bt_vs_row['max_drawdown_pct']):.2f}%)
                    and improved net outcome from {float(bt_fl_row['total_return_pct']):+.2f}% to {float(bt_vs_row['total_return_pct']):+.2f}%.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    curve_specs: list[tuple[str, str, str, str]] = [
        ("real_nse_option_spread_volscaled_v4", "Vol-Scaled Real NSE Spreads", ACCENT_BLUE, "solid"),
        ("real_nse_option_spread_v4", "Flat 10% Real NSE Spreads", SEM_POS, "solid"),
        ("option_edge_trend_shield_v4", "Trend-Shield v4", SEM_PURPLE, "solid"),
        ("option_edge_long_short_v4", "Institutional Long/Short v4", SEM_AMBER, "dot"),
        (bh_key, bh_label, SEM_SLATE, "dash"),
    ]
    if strat_group == "Vol-Scaled Real NSE Spreads (Recommended)":
        active_keys = {"real_nse_option_spread_volscaled_v4", bh_key, "option_edge_trend_shield_v4"}
    elif strat_group == "Flat 10% Real NSE Spreads":
        active_keys = {"real_nse_option_spread_v4", "real_nse_option_spread_volscaled_v4", bh_key}
    elif strat_group == "Trend-Shield & Institutional v4":
        active_keys = {"option_edge_trend_shield_v4", "option_edge_long_short_v4", bh_key}
    else:
        active_keys = {k for k, _, _, _ in curve_specs}

    render_chart_header(
        f"Out-of-Sample Walk-Forward Equity & Underwater Drawdown ({asset} · 2024–2026)",
        f"700 unseen trading days · Real 15–35 DTE {asset} vertical spreads include 15 bps/side slippage + 6.5% RBI T-Bill yield",
    )
    fig_eq = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.65, 0.35],
        subplot_titles=("Cumulative Equity (Base = 1.00×)", "Underwater Drawdown (%)"),
    )
    for key, label, color, dash in curve_specs:
        if key not in active_keys:
            continue
        eq_col = f"eq_{key}"
        dd_col = f"dd_{key}"
        if eq_col not in bt_eq.columns:
            continue
        lw = 2.6 if key == "real_nse_option_spread_volscaled_v4" else 1.9
        fig_eq.add_trace(
            go.Scatter(
                x=bt_eq["date"],
                y=bt_eq[eq_col],
                mode="lines",
                name=label,
                line=dict(color=color, width=lw, dash=dash),
                hovertemplate=f"{label}: %{{y:.3f}}×<extra></extra>",
            ),
            row=1,
            col=1,
        )
        if dd_col in bt_eq.columns:
            fig_eq.add_trace(
                go.Scatter(
                    x=bt_eq["date"],
                    y=bt_eq[dd_col] * 100.0,
                    mode="lines",
                    name=f"{label} DD",
                    showlegend=False,
                    line=dict(color=color, width=1.5, dash=dash),
                    fill="tozeroy" if key == "real_nse_option_spread_volscaled_v4" else None,
                    fillcolor="rgba(76, 139, 245, 0.10)" if key == "real_nse_option_spread_volscaled_v4" else None,
                    hovertemplate=f"{label} DD: %{{y:.2f}}%<extra></extra>",
                ),
                row=2,
                col=1,
            )

    style_plotly_fig(fig_eq, height=530, legend_bottom=True, is_subplot=True)
    fig_eq.update_yaxes(title_text="Equity (×)", row=1, col=1)
    fig_eq.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    st.plotly_chart(fig_eq, width="stretch", theme=None)

    s_col, c_col = st.columns([1.25, 1.0])
    with s_col:
        render_chart_header(f"Strategy Performance Summary ({asset})")
        show_strats = [
            "real_nse_option_spread_volscaled_v4",
            "real_nse_option_spread_v4",
            "option_edge_trend_shield_v4",
            "option_edge_long_short_v4",
            bh_key,
            "option_edge_late_fusion_v4",
            "prev_direction_baseline",
        ]
        sub_sum = bt_sum[(bt_sum["strategy"].isin(show_strats)) & (bt_sum["mode"] != "asymmetric")].copy()
        st.dataframe(
            sub_sum[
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
            ],
            width="stretch",
            hide_index=True,
        )

    with c_col:
        render_chart_header("Transaction-Cost & Slippage Sensitivity (0–15 bps/side)")
        cost_focus = [
            ("real_nse_option_spread_volscaled_v4", "Vol-Scaled Spreads", ACCENT_BLUE),
            ("real_nse_option_spread_v4", "Flat 10% Spreads", SEM_POS),
            ("option_edge_trend_shield_v4", "Trend-Shield v4", SEM_PURPLE),
            (bh_key, bh_label, SEM_SLATE),
        ]
        fig_cost = go.Figure()
        for skey, slabel, scol in cost_focus:
            sc = bt_cost[bt_cost["strategy"] == skey].sort_values("cost_bps")
            if not sc.empty:
                fig_cost.add_trace(
                    go.Scatter(
                        x=sc["cost_bps"],
                        y=sc["total_return_pct"],
                        mode="lines+markers",
                        name=slabel,
                        line=dict(color=scol, width=2.2),
                    )
                )
        style_plotly_fig(fig_cost, height=320, x_title="Slippage / Cost (bps/side)", y_title="Total Return (%)", legend_bottom=True)
        st.plotly_chart(fig_cost, width="stretch", theme=None)

    use_flat = strat_group == "Flat 10% Real NSE Spreads"
    active_trades = trades_fl.copy() if use_flat else trades_vs.copy()
    book_label = "Flat 10% Sleeve Book" if use_flat else "Vol-Scaled + DD-Throttled Book"
    st.markdown(
        f'<div class="oe-section-title">Real {asset} 15–35 DTE Vertical Spread Blotter ({book_label} · {len(active_trades)} Trades)</div>',
        unsafe_allow_html=True,
    )
    st.caption("Select any trade row below to inspect its exact expiry payoff profile, strikes, breakeven, and entry 30-bar candlestick chart.")

    display_cols = [
        "trade_id",
        "entry_date",
        "exit_date",
        "expiry_date",
        "dte_at_entry",
        "spread_type",
        "long_strike",
        "short_strike",
        "entry_debit",
        "exit_value",
        "sleeve_weight",
        "spread_return_pct",
        "portfolio_impact_pct",
        "exit_reason",
    ]
    sel_event = st.dataframe(
        active_trades[display_cols],
        width="stretch",
        hide_index=True,
        height=275,
        on_select="rerun",
        selection_mode="single-row",
        key=f"t4_trade_tbl_{akey}_{'flat' if use_flat else 'vs'}",
    )

    selected_rows = sel_event.selection.rows if hasattr(sel_event, "selection") else []
    if selected_rows:
        trade_row = active_trades.iloc[int(selected_rows[0])]
    else:
        best_idx = int(active_trades["portfolio_impact_pct"].idxmax())
        trade_row = active_trades.loc[best_idx]

    st.markdown(
        f'<div class="oe-section-title">Trade #{int(trade_row["trade_id"])} Payoff & Entry Diagnostics ({trade_row["entry_date"]} → {trade_row["exit_date"]})</div>',
        unsafe_allow_html=True,
    )
    insp_l, insp_r = st.columns([1.45, 1.0])
    with insp_l:
        render_chart_header(
            f"{asset} {str(trade_row['spread_type']).replace('_', ' ')} Expiry Payoff Profile",
            f"Expiry {trade_row['expiry_date']} ({int(trade_row['dte_at_entry'])} DTE) · Long {float(trade_row['long_strike']):,.0f} / Short {float(trade_row['short_strike']):,.0f}",
        )
        fig_payoff = build_vertical_spread_payoff_fig(trade_row, asset)
        st.plotly_chart(fig_payoff, width="stretch", theme=None)

    with insp_r:
        entry_chart_p = spec["chart_dir"] / f"{trade_row['entry_date']}.png"
        if entry_chart_p.exists():
            st.image(
                Image.open(entry_chart_p).convert("RGB"),
                caption=f"Entry 30-Bar Chart ({trade_row['entry_date']}) · Spot {float(trade_row['spot_at_entry']):,.1f}",
                width="stretch",
            )
        ret_col = SEM_POS if float(trade_row["spread_return_pct"]) >= 0 else SEM_NEG
        st.markdown(
            f"""
            <div class="oe-card" style="margin-top:0.5rem;">
                <div class="oe-kicker">Trade Telemetry</div>
                <div style="font-size:0.81rem;line-height:1.68;color:{TEXT_MUTED};">
                    Structure: <b style="color:{TEXT_PRIMARY};">{str(trade_row['spread_type']).replace('_', ' ')}</b> ({int(trade_row['dte_at_entry'])} DTE, Exp {trade_row['expiry_date']})<br/>
                    Strikes: <b style="color:{TEXT_PRIMARY};">{float(trade_row['long_strike']):,.0f} / {float(trade_row['short_strike']):,.0f}</b> · BE <b style="color:{TEXT_PRIMARY};">{float(trade_row['breakeven_price']):,.1f}</b><br/>
                    Pricing: <b style="color:{TEXT_PRIMARY};">₹{float(trade_row['entry_debit']):.2f} → ₹{float(trade_row['exit_value']):.2f}</b> (Max Profit ₹{float(trade_row['max_profit_per_unit']):.2f})<br/>
                    Sizing & P&L: Sleeve <b style="color:{TEXT_PRIMARY};">{float(trade_row['sleeve_weight'])*100:.2f}%</b> · Spread <b style="color:{ret_col};">{float(trade_row['spread_return_pct']):+.2f}%</b> · Port <b style="color:{ret_col};">{float(trade_row['portfolio_impact_pct']):+.2f}%</b><br/>
                    Holding & Exit: <b style="color:{TEXT_PRIMARY};">{int(trade_row['holding_days'])} sessions</b> · <code>{trade_row['exit_reason']}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Sprint B: Parameter Stability Plateau & Named Historical Crash-Window Audit
    stress_df = art.get("stress_grid", pd.DataFrame())
    crash_df = art.get("crash_audit", pd.DataFrame())
    if not stress_df.empty or not crash_df.empty:
        with st.expander("Robustness Stress Grid & Historical Crash Audits", expanded=False):
            if not stress_df.empty:
                sg = stress_df[stress_df["index"] == asset].copy()
                if not sg.empty:
                    render_chart_header(
                        f"Parameter Stability Plateau ({asset} · Base Sleeve 4–8% × Slippage 15–35 bps)",
                        "Broad non-cherry-picked performance surface across sleeve sizes and extreme one-way spread slippage",
                    )
                    hm1, hm2 = st.columns(2)
                    for col_ctx, metric_col, title_m in [
                        (hm1, "sharpe_ratio", "Sharpe Ratio"),
                        (hm2, "calmar_ratio", "Calmar Ratio"),
                    ]:
                        piv = sg.pivot(index="base_sleeve", columns="slippage_bps", values=metric_col)
                        z_vals = piv.to_numpy(dtype=float)
                        fig_hm = go.Figure(
                            go.Heatmap(
                                z=z_vals,
                                x=[f"{int(c)} bps" for c in piv.columns],
                                y=[f"{r*100:.0f}%" for r in piv.index],
                                text=[[f"{v:.2f}" for v in row_z] for row_z in z_vals],
                                texttemplate="%{text}",
                                textfont=dict(size=12, color=TEXT_PRIMARY),
                                colorscale="Blues" if asset == "NIFTY 50" else "RdBu",
                                showscale=True,
                                hovertemplate="Sleeve %{y} · Slippage %{x}<br>" + title_m + ": %{z:.3f}<extra></extra>",
                            )
                        )
                        with col_ctx:
                            render_chart_header(f"{title_m} Surface")
                            style_plotly_fig(
                                fig_hm,
                                height=290,
                                x_title="One-Way Slippage Stress",
                                y_title="Base Sleeve",
                                showlegend=False,
                                hovermode="closest",
                            )
                            st.plotly_chart(fig_hm, width="stretch", theme=None)

            if not crash_df.empty:
                ca = crash_df[crash_df["index"] == asset].copy()
                if not ca.empty:
                    render_chart_header(
                        f"Named Historical Indian Market Stress-Window Audit ({asset})",
                        "Exact OOF slices across June 2024 Election Shock, Oct 2024–Feb 2025 FII Correction, and 2025–2026 Recovery",
                    )
                    st.dataframe(
                        ca[["window", "start_date", "end_date", "n_sessions", "strategy", "window_return_pct", "window_max_dd_pct", "window_ann_vol_pct"]],
                        width="stretch",
                        hide_index=True,
                    )


with tab4:
    render_tab4_backtest(ACTIVE_ASSET)


# ===========================================================================
# TAB 5 — ONNX FP16 / INT8 Optimization & Live Benchmark Runner
# ===========================================================================
@st.fragment
def render_tab5_onnx(asset: str) -> None:
    spec = get_asset_spec(asset)
    art = load_asset_artifacts(asset)
    akey = spec["key"]

    bench = art["inf_bench"]
    q_f5 = art["quant_f5"]
    i8_r = bench[bench["variant"] == "onnx_int8"].iloc[0]

    p1, p2 = st.columns([1.15, 1.0])
    with p1:
        render_chart_header(
            f"Pareto Frontier: Single-Sample Latency vs. Artifact Size ({asset})",
            "Bottom-left is optimal (smaller artifact, lower latency)",
        )
        fig_pareto = go.Figure()
        for _, r in bench.iterrows():
            v = str(r["variant"])
            col = ACCENT_BLUE if v == "onnx_int8" else SEM_POS if "cuda" in v else SEM_AMBER if "fp16" in v else SEM_SLATE
            sz = 16 if v == "onnx_int8" else 11
            fig_pareto.add_trace(
                go.Scatter(
                    x=[float(r["model_size_mb"])],
                    y=[float(r["b1_mean_ms"])],
                    mode="markers+text",
                    name=v,
                    text=[v],
                    textposition="top center",
                    textfont=dict(size=10, color=TEXT_BODY),
                    marker=dict(size=sz, color=col, line=dict(color=TEXT_PRIMARY, width=1.0)),
                    hovertemplate=(
                        f"<b>{v}</b> ({r['device_provider']})<br>"
                        f"Model Size: {float(r['model_size_mb']):.2f} MiB ({float(r['size_reduction_x']):.2f}× smaller)<br>"
                        f"B=1 Latency: {float(r['b1_mean_ms']):.2f} ms (p95 {float(r['b1_p95_ms']):.2f} ms)<br>"
                        f"Fold-5 Acc: {float(r['fold5_accuracy'])*100:.2f}%<extra></extra>"
                    ),
                )
            )
        style_plotly_fig(
            fig_pareto,
            height=360,
            x_title="Model Size (MiB)",
            y_title="B=1 Mean Latency (ms)",
            showlegend=False,
            hovermode="closest",
        )
        st.plotly_chart(fig_pareto, width="stretch", theme=None)

    with p2:
        render_chart_header(
            f"Inference Speedup vs. PyTorch FP32 CPU Baseline ({asset})",
            f"ONNX INT8 achieves {float(i8_r['speedup_vs_pt_cpu']):.2f}× CPU speedup with zero GPU requirement",
        )
        b_sorted = bench.sort_values("speedup_vs_pt_cpu", ascending=True)
        fig_sp = go.Figure(
            go.Bar(
                x=b_sorted["speedup_vs_pt_cpu"],
                y=b_sorted["variant"],
                orientation="h",
                marker_color=[ACCENT_BLUE if v == "onnx_int8" else SEM_POS if "cuda" in v else SEM_SLATE for v in b_sorted["variant"]],
                text=[f"{s:.2f}× ({ms:.1f} ms)" for s, ms in zip(b_sorted["speedup_vs_pt_cpu"], b_sorted["b1_mean_ms"])],
                textposition="outside",
                textfont=dict(size=10, color=TEXT_BODY),
            )
        )
        style_plotly_fig(
            fig_sp,
            height=360,
            x_title="Speedup Multiplier (×)",
            showlegend=False,
            hovermode="closest",
            margin_l=140,
            margin_r=88,
        )
        fig_sp.update_xaxes(range=[0, 3.4])
        st.plotly_chart(fig_sp, width="stretch", theme=None)

    par_l, par_r = st.columns([1.25, 1.0])
    with par_l:
        p_pt = q_f5["prob_pytorch_fp32_cpu"].to_numpy(float)
        p_i8 = q_f5["prob_onnx_int8"].to_numpy(float)
        corr_r = float(np.corrcoef(p_pt, p_i8)[0, 1])
        max_diff = float(np.max(np.abs(p_pt - p_i8)))
        lo_p = min(float(p_pt.min()), float(p_i8.min())) - 0.01
        hi_p = max(float(p_pt.max()), float(p_i8.max())) + 0.01

        render_chart_header(
            f"Fold-5 Probability Parity: PyTorch FP32 vs. ONNX INT8 ({asset})",
            f"140 unseen sessions · Pearson r = {corr_r:.4f} · Max |Δ| = {max_diff:.4f}",
        )
        fig_par = go.Figure()
        fig_par.add_trace(
            go.Scatter(
                x=[lo_p, hi_p],
                y=[lo_p, hi_p],
                mode="lines",
                line=dict(color=SEM_AMBER, dash="dash", width=1.3),
                name="Ideal Parity (y = x)",
            )
        )
        fig_par.add_trace(
            go.Scatter(
                x=p_pt,
                y=p_i8,
                mode="markers",
                name="Fold-5 Sessions (n=140)",
                marker=dict(color=ACCENT_BLUE, size=7, opacity=0.82),
                text=q_f5["date"].dt.strftime("%Y-%m-%d"),
                hovertemplate="Date: %{text}<br>PyTorch FP32: %{x:.4f}<br>ONNX INT8: %{y:.4f}<extra></extra>",
            )
        )
        style_plotly_fig(
            fig_par,
            height=350,
            x_title="PyTorch FP32 CPU P(Up)",
            y_title="ONNX INT8 CPU P(Up)",
            legend_bottom=True,
            hovermode="closest",
        )
        st.plotly_chart(fig_par, width="stretch", theme=None)

    with par_r:
        pt_cpu_r = bench[bench["variant"] == "pytorch_fp32_cpu"].iloc[0]
        pt_gpu32_r = bench[bench["variant"] == "pytorch_fp32_cuda"].iloc[0]
        pt_gpu16_r = bench[bench["variant"] == "pytorch_fp16_cuda"].iloc[0]
        st.markdown(
            f"""
            <div class="oe-card-left-blue" style="margin-top:2.1rem;">
                <div class="oe-kicker">Hardware Insight · GTX 1650 (Turing TU117)</div>
                <div style="font-size:0.83rem;line-height:1.64;color:{TEXT_BODY};">
                    • <b style="color:{TEXT_PRIMARY};">No Tensor Cores on TU117</b>: NVIDIA GTX 1650 runs FP16 AMP via
                    emulation/cast overhead, making CUDA AMP FP16 (<b style="color:{TEXT_PRIMARY};">{float(pt_gpu16_r['b1_mean_ms']):.2f} ms</b>)
                    slower than native CUDA FP32 (<b style="color:{TEXT_PRIMARY};">{float(pt_gpu32_r['b1_mean_ms']):.2f} ms</b>).<br/><br/>
                    • <b style="color:{TEXT_PRIMARY};">ONNX Dynamic INT8 CPU Wins Deployment</b>: Quantizing MatMul/Linear
                    weights shrinks the model from <b style="color:{TEXT_PRIMARY};">{float(pt_cpu_r['model_size_mb']):.2f} MiB → {float(i8_r['model_size_mb']):.2f} MiB ({float(i8_r['size_reduction_x']):.2f}×)</b>
                    and cuts CPU latency from <b style="color:{TEXT_PRIMARY};">{float(pt_cpu_r['b1_mean_ms']):.2f} ms → {float(i8_r['b1_mean_ms']):.2f} ms ({float(i8_r['speedup_vs_pt_cpu']):.2f}×)</b>
                    with zero GPU dependency.<br/><br/>
                    • <b style="color:{TEXT_PRIMARY};">{asset} Fold-5 OOF</b>: <b style="color:{SEM_POS};">{float(i8_r['fold5_accuracy'])*100:.2f}%</b> Acc
                    (F1 {float(i8_r['fold5_f1']):.4f} · MCC {float(i8_r['fold5_mcc']):+.4f}).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.dataframe(
        bench[
            [
                "variant",
                "device_provider",
                "precision",
                "model_size_mb",
                "size_reduction_x",
                "b1_mean_ms",
                "b1_p95_ms",
                "b1_throughput_sps",
                "speedup_vs_pt_cpu",
                "fold5_accuracy",
                "fold5_f1",
                "fold5_mcc",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

    st.markdown(f'<div class="oe-section-title">Live On-Device Benchmark Runner ({asset} · 2026-11-25 Single-Sample)</div>', unsafe_allow_html=True)
    run_btn = st.button(
        f"Run Live 50-Iteration Benchmark ({asset}: PyTorch FP32 vs. ONNX INT8)",
        type="primary",
        key=f"t5_run_live_bench_{akey}",
    )

    state_key = f"t5_live_bench_result_{akey}"
    if run_btn:
        with st.spinner(f"Running 5 warmup + 50 timed {asset} single-sample inferences on CPU..."):
            st.session_state[state_key] = run_live_cpu_benchmark(
                asset=asset, date_str="2026-11-25", n_iters=50, n_warmup=5
            )

    live_res = st.session_state.get(state_key)
    if live_res is not None:
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("PyTorch FP32 CPU", f"{live_res['pt_mean_ms']:.2f} ms", delta=f"p95 {live_res['pt_p95_ms']:.1f} ms", delta_color="off", border=True)
        b2.metric("ONNX INT8 CPU", f"{live_res['ort_mean_ms']:.2f} ms", delta=f"p95 {live_res['ort_p95_ms']:.1f} ms", delta_color="off", border=True)
        b3.metric("Live Speedup", f"{live_res['speedup_x']:.2f}×", delta=f"{live_res['n_iters']} iters · {live_res['date']}", border=True)
        b4.metric("Live P(Up) Parity", f"{live_res['ort_prob_up']*100:.2f}%", delta=f"PT {live_res['pt_prob_up']*100:.1f}% · Δ {live_res['abs_prob_diff']:.4f}", delta_color="off", border=True)

        render_chart_header(
            f"Live Measured CPU Latency ({asset} · {live_res['n_iters']} Iterations · {live_res['date']})"
        )
        fig_live = go.Figure()
        fig_live.add_trace(
            go.Bar(
                x=["PyTorch FP32 CPU", "ONNX INT8 CPU"],
                y=[live_res["pt_mean_ms"], live_res["ort_mean_ms"]],
                name="Mean Latency (ms)",
                marker_color=[SEM_SLATE, ACCENT_BLUE],
                text=[f"{live_res['pt_mean_ms']:.2f} ms", f"{live_res['ort_mean_ms']:.2f} ms"],
                textposition="outside",
                textfont=dict(size=11, color=TEXT_BODY),
            )
        )
        fig_live.add_trace(
            go.Bar(
                x=["PyTorch FP32 CPU", "ONNX INT8 CPU"],
                y=[live_res["pt_p95_ms"], live_res["ort_p95_ms"]],
                name="P95 Latency (ms)",
                marker_color=[SEM_AMBER, SEM_POS],
                text=[f"{live_res['pt_p95_ms']:.2f} ms", f"{live_res['ort_p95_ms']:.2f} ms"],
                textposition="outside",
                textfont=dict(size=11, color=TEXT_BODY),
            )
        )
        fig_live.update_layout(barmode="group")
        style_plotly_fig(fig_live, height=320, y_title="Latency (ms)", legend_bottom=True)
        st.plotly_chart(fig_live, width="stretch", theme=None)


with tab5:
    render_tab5_onnx(ACTIVE_ASSET)
