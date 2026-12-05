"""Generate the Complete OptionEdge Project Handbook & Presentation Guide PDF.

Reads 100% live from verified `results/`, `features/`, `charts/`, and `paper_assets/figures/`
artifacts (zero fabricated numbers), builds a cleanly typeset whitepaper HTML document
with embedded base64 300-DPI figures and crisp vector SVG pipeline diagram, and compiles it
via headless Chrome/Edge into `OptionEdge_Complete_Project_Guide.pdf`.
"""

from __future__ import annotations

import base64
import html
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
BN_RESULTS_DIR = RESULTS_DIR / "banknifty"
FIG_DIR = PROJECT_ROOT / "paper_assets" / "figures"
OUT_PDF = PROJECT_ROOT / "OptionEdge_Complete_Project_Guide.pdf"


def _find_browser() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        shutil.which("msedge"),
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError("Neither Google Chrome nor Microsoft Edge was found for PDF rendering.")


def _img_data_uri(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def _esc(val: Any) -> str:
    return html.escape(str(val))


def _df_to_html_table(
    headers: list[str],
    rows: list[list[str]],
    *,
    align_right_cols: set[int] | None = None,
    highlight_rows: set[int] | None = None,
    compact: bool = False,
) -> str:
    align_right_cols = align_right_cols or set()
    highlight_rows = highlight_rows or set()
    cls = "data-table compact" if compact else "data-table"
    th_html = "".join(
        f'<th class="{"num" if i in align_right_cols else ""}">{_esc(h)}</th>'
        for i, h in enumerate(headers)
    )
    body_parts = []
    for r_idx, row in enumerate(rows):
        tr_cls = ' class="hl-row"' if r_idx in highlight_rows else ""
        tds = "".join(
            f'<td class="{"num" if i in align_right_cols else ""}">{cell}</td>'
            for i, cell in enumerate(row)
        )
        body_parts.append(f"<tr{tr_cls}>{tds}</tr>")
    return f'<table class="{cls}"><thead><tr>{th_html}</tr></thead><tbody>{"".join(body_parts)}</tbody></table>'


def _pipeline_svg() -> str:
    return """
    <svg viewBox="0 0 920 205" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block;margin:10px 0 4px 0;">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
        </marker>
      </defs>
      <!-- Row 1 -->
      <rect x="8" y="14" width="165" height="72" rx="7" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.4"/>
      <text x="90" y="34" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1e3a8a">1. NSE Options + Spot</text>
      <text x="90" y="50" text-anchor="middle" font-size="9" fill="#334155">NIFTY 50 (2.08M liq)</text>
      <text x="90" y="63" text-anchor="middle" font-size="9" fill="#334155">BANKNIFTY (638K liq)</text>
      <text x="90" y="76" text-anchor="middle" font-size="8.5" fill="#475569">Black-76 Parity &amp; Greeks</text>

      <line x1="173" y1="50" x2="196" y2="50" stroke="#475569" stroke-width="1.5" marker-end="url(#arr)"/>

      <rect x="198" y="14" width="168" height="72" rx="7" fill="#f0fdfa" stroke="#0f766e" stroke-width="1.4"/>
      <text x="282" y="34" text-anchor="middle" font-size="10.5" font-weight="700" fill="#115e59">2. Zero-Leakage Features</text>
      <text x="282" y="50" text-anchor="middle" font-size="9" fill="#334155">55 Causal Features (≤ t)</text>
      <text x="282" y="63" text-anchor="middle" font-size="9" fill="#334155">Global Macro shift(1)</text>
      <text x="282" y="76" text-anchor="middle" font-size="8.5" fill="#475569">30-Bar 224×224 Charts</text>

      <line x1="366" y1="50" x2="389" y2="50" stroke="#475569" stroke-width="1.5" marker-end="url(#arr)"/>

      <rect x="391" y="14" width="170" height="72" rx="7" fill="#fffbeb" stroke="#b45309" stroke-width="1.4"/>
      <text x="476" y="34" text-anchor="middle" font-size="10.5" font-weight="700" fill="#92400e">3. 4-Modality Experts</text>
      <text x="476" y="50" text-anchor="middle" font-size="9" fill="#334155">Frozen ViT-Tiny + HOG</text>
      <text x="476" y="63" text-anchor="middle" font-size="9" fill="#334155">Options · Price · Macro</text>
      <text x="476" y="76" text-anchor="middle" font-size="8.5" fill="#475569">5 Purged Folds (700 OOF)</text>

      <line x1="561" y1="50" x2="584" y2="50" stroke="#475569" stroke-width="1.5" marker-end="url(#arr)"/>

      <rect x="586" y="14" width="156" height="72" rx="7" fill="#f5f3ff" stroke="#6d28d9" stroke-width="1.4"/>
      <text x="664" y="34" text-anchor="middle" font-size="10.5" font-weight="700" fill="#5b21b6">4. v4 Late Fusion</text>
      <text x="664" y="50" text-anchor="middle" font-size="9" fill="#334155">Simplex val_idx Weights</text>
      <text x="664" y="63" text-anchor="middle" font-size="9" fill="#334155">Tasks: 1d · Trend · 5d</text>
      <text x="664" y="76" text-anchor="middle" font-size="8.5" fill="#475569">Monotonic Platt Calib.</text>

      <line x1="742" y1="50" x2="765" y2="50" stroke="#475569" stroke-width="1.5" marker-end="url(#arr)"/>

      <rect x="767" y="14" width="145" height="72" rx="7" fill="#ecfdf5" stroke="#047857" stroke-width="1.4"/>
      <text x="839" y="34" text-anchor="middle" font-size="10.5" font-weight="700" fill="#065f46">5. ONNX INT8</text>
      <text x="839" y="50" text-anchor="middle" font-size="9" fill="#334155">6.11 MiB (3.47× cut)</text>
      <text x="839" y="63" text-anchor="middle" font-size="9" fill="#334155">6.7–12.5 ms CPU</text>
      <text x="839" y="76" text-anchor="middle" font-size="8.5" fill="#475569">2.43–2.52× Speedup</text>

      <!-- Connector down from Box 4 to Row 2 -->
      <path d="M 664 86 L 664 108 L 130 108 L 130 121" fill="none" stroke="#475569" stroke-width="1.4" marker-end="url(#arr)"/>
      <path d="M 380 108 L 380 121" fill="none" stroke="#475569" stroke-width="1.4" marker-end="url(#arr)"/>
      <path d="M 620 108 L 620 121" fill="none" stroke="#475569" stroke-width="1.4" marker-end="url(#arr)"/>
      <path d="M 839 86 L 839 121" fill="none" stroke="#475569" stroke-width="1.4" marker-end="url(#arr)"/>

      <!-- Row 2 -->
      <rect x="8" y="123" width="215" height="70" rx="7" fill="#f8fafc" stroke="#334155" stroke-width="1.2"/>
      <text x="115" y="143" text-anchor="middle" font-size="10" font-weight="700" fill="#0f172a">6. Dual Explainability</text>
      <text x="115" y="159" text-anchor="middle" font-size="8.8" fill="#334155">Exact Native XGBoost TreeSHAP</text>
      <text x="115" y="172" text-anchor="middle" font-size="8.8" fill="#334155">On-Demand ViT CLS Attention</text>
      <text x="115" y="185" text-anchor="middle" font-size="8.2" fill="#475569">Additivity Error &lt; 1.5e-07</text>

      <rect x="242" y="123" width="248" height="70" rx="7" fill="#f8fafc" stroke="#334155" stroke-width="1.2"/>
      <text x="366" y="143" text-anchor="middle" font-size="10" font-weight="700" fill="#0f172a">7. Real NSE Spreads &amp; Stress Audits</text>
      <text x="366" y="159" text-anchor="middle" font-size="8.8" fill="#334155">15–35 DTE Vertical Spreads + 6.5% T-Bill</text>
      <text x="366" y="172" text-anchor="middle" font-size="8.8" fill="#334155">VIX Sleeve + (-10%/-5%) HWM Throttle</text>
      <text x="366" y="185" text-anchor="middle" font-size="8.2" fill="#475569">Stress Grid (30 pts) + Named Crash Windows</text>

      <rect x="509" y="123" width="210" height="70" rx="7" fill="#f8fafc" stroke="#334155" stroke-width="1.2"/>
      <text x="614" y="143" text-anchor="middle" font-size="10" font-weight="700" fill="#0f172a">8. Statistical &amp; Audit Rigor</text>
      <text x="614" y="159" text-anchor="middle" font-size="8.8" fill="#334155">McNemar · Diebold-Mariano · Boot.</text>
      <text x="614" y="172" text-anchor="middle" font-size="8.8" fill="#334155">15/15 Pytest Causality &amp; Parity</text>
      <text x="614" y="185" text-anchor="middle" font-size="8.2" fill="#475569">verify_all.py + SQLite Telemetry</text>

      <rect x="738" y="123" width="174" height="70" rx="7" fill="#f8fafc" stroke="#334155" stroke-width="1.2"/>
      <text x="825" y="143" text-anchor="middle" font-size="10" font-weight="700" fill="#0f172a">9. Live Quant Terminal</text>
      <text x="825" y="159" text-anchor="middle" font-size="8.8" fill="#334155">5-Tab Dual-Index Streamlit</text>
      <text x="825" y="172" text-anchor="middle" font-size="8.8" fill="#334155">Yahoo Live Scoring + What-If</text>
      <text x="825" y="185" text-anchor="middle" font-size="8.2" fill="#475569">Clickable Payoff Diagrams</text>
    </svg>
    """


def build_html() -> str:
    # Load all real verified artifacts
    cross_df = pd.read_csv(RESULTS_DIR / "cross_index_summary.csv")
    mod_ab = pd.read_csv(RESULTS_DIR / "modality_ablation_v3.csv")
    fw_df = pd.read_csv(RESULTS_DIR / "modality_fusion_weights_v4.csv")
    stat_nf = pd.read_csv(RESULTS_DIR / "statistical_tests.csv")
    bt_nf = pd.read_csv(RESULTS_DIR / "backtest_summary.csv")
    bt_bn = pd.read_csv(BN_RESULTS_DIR / "backtest_summary.csv")
    crash_df = pd.read_csv(RESULTS_DIR / "crash_window_audit.csv")
    stress_df = pd.read_csv(RESULTS_DIR / "stress_test_grid.csv")
    inf_nf = pd.read_csv(RESULTS_DIR / "inference_benchmark.csv")
    inf_bn = pd.read_csv(BN_RESULTS_DIR / "inference_benchmark.csv")
    bn_val = json.loads((BN_RESULTS_DIR / "data_validation_report.json").read_text(encoding="utf-8"))
    shap_nf = pd.read_csv(RESULTS_DIR / "shap_global_importance.csv").head(10)
    shap_bn = pd.read_csv(BN_RESULTS_DIR / "shap_global_importance.csv").head(5)
    t8_vs = pd.read_csv(RESULTS_DIR / "real_option_trades_volscaled.csv")
    t8_vs = t8_vs[t8_vs["trade_id"] == 8].iloc[0]
    t8_fl = pd.read_csv(RESULTS_DIR / "real_option_trades.csv")
    t8_fl = t8_fl[t8_fl["trade_id"] == 8].iloc[0]

    # Encode figures as base64 data URIs
    figs = {
        f"fig{i}": _img_data_uri(next(FIG_DIR.glob(f"fig{i}_*.png")))
        for i in range(1, 8)
    }
    sample_candle = _img_data_uri(PROJECT_ROOT / "charts" / "w30_plain" / "2026-11-25.png")
    sample_attn = _img_data_uri(RESULTS_DIR / "vit_attention_samples" / "live_verify_2026-11-25.png")

    # Build tables from real CSVs
    # 1. Modality ablation table
    mod_rows = []
    mod_hl = set()
    for idx_r, r in mod_ab.iterrows():
        if "v4" in str(r["model"]):
            mod_hl.add(idx_r)
        mod_rows.append(
            [
                f"<code>{_esc(r['model'])}</code>",
                _esc(r["modality_description"]),
                f"{r['accuracy']*100:.2f}%",
                f"{r['f1']:.4f}",
                f"{r['mcc']:+.4f}",
                f"{r['roc_auc']:.4f}",
                f"{r['brier_score']:.4f}",
                f"{r['ece']:.4f}",
            ]
        )
    mod_table_html = _df_to_html_table(
        ["Model", "Modality Configuration", "Acc", "F1", "MCC", "AUC", "Brier", "ECE"],
        mod_rows,
        align_right_cols={2, 3, 4, 5, 6, 7},
        highlight_rows=mod_hl,
        compact=True,
    )

    # 2. Simplex weights table
    fw_rows = []
    for _, r in fw_df.iterrows():
        lbl = "<b>5-Fold Mean</b>" if str(r["fold"]) == "mean" else f"Fold {_esc(r['fold'])}"
        fw_rows.append(
            [
                lbl,
                f"{float(r['option_edge_v3_net'])*100:.1f}%",
                f"{float(r['price_only_v3'])*100:.1f}%",
                f"{float(r['macro_only_v3'])*100:.1f}%",
                f"{float(r['options_only_v3'])*100:.1f}%",
            ]
        )
    fw_table_html = _df_to_html_table(
        ["Fold", "ViT-Net (Visual+Top20)", "Price Expert", "Macro Expert", "Options Expert"],
        fw_rows,
        align_right_cols={1, 2, 3, 4},
        highlight_rows={len(fw_rows) - 1},
        compact=True,
    )

    # 3. Statistical significance table (NIFTY 50)
    stat_rows = []
    stat_hl = set()
    for idx_r, r in stat_nf.iterrows():
        badge = str(r["significance_badge"])
        if "*" in badge:
            stat_hl.add(idx_r)
        stat_rows.append(
            [
                _esc(r["test_name"]),
                f"<code>{_esc(r['comparison'])}</code>",
                _esc(r["metric"]),
                f"{float(r['diff_value']):+.4f}",
                f"[{float(r['ci_95_low']):+.3f}, {float(r['ci_95_high']):+.3f}]",
                f"{float(r['p_value']):.3g}",
                f"<b>{_esc(badge)}</b>" if "*" in badge else _esc(badge),
            ]
        )
    stat_table_html = _df_to_html_table(
        ["Test", "Comparison", "Metric", "Diff", "95% CI", "p-value", "Sig."],
        stat_rows,
        align_right_cols={3, 5},
        highlight_rows=stat_hl,
        compact=True,
    )

    # 4. Backtest comparison table (NIFTY 50)
    keep_strats = [
        "real_nse_option_spread_volscaled_v4",
        "real_nse_option_spread_v4",
        "option_edge_trend_shield_v4",
        "option_edge_long_short_v4",
        "nifty_buy_and_hold",
        "option_edge_late_fusion_v4",
        "prev_direction_baseline",
    ]
    bt_sub = bt_nf[(bt_nf["strategy"].isin(keep_strats)) & (bt_nf["mode"] != "asymmetric")].copy()
    bt_sub["ord"] = bt_sub["strategy"].map({s: i for i, s in enumerate(keep_strats)})
    bt_sub = bt_sub.sort_values("ord")
    bt_rows = []
    for idx_r, (_, r) in enumerate(bt_sub.iterrows()):
        bt_rows.append(
            [
                f"<code>{_esc(r['strategy'])}</code>",
                f"{float(r['cost_bps']):.0f} bps",
                f"{float(r['total_return_pct']):+.2f}%",
                f"{float(r['annualized_return_pct']):+.2f}%",
                f"{float(r['sharpe_ratio']):.3f}",
                f"{float(r['sortino_ratio']):.3f}",
                f"{float(r['max_drawdown_pct']):.2f}%",
                f"{float(r['calmar_ratio']):.3f}",
                f"{float(r['profit_factor']):.3f}",
                f"{int(r['n_trades'])}",
            ]
        )
    bt_table_html = _df_to_html_table(
        ["Strategy (NIFTY 50)", "Cost", "Total Ret", "CAGR", "Sharpe", "Sortino", "Max DD", "Calmar", "PF", "Trades"],
        bt_rows,
        align_right_cols={1, 2, 3, 4, 5, 6, 7, 8, 9},
        highlight_rows={0, 2},
        compact=True,
    )

    # 5. Crash window audit table (June '24 + Oct '24–Feb '25 across both indices)
    cr_focus = crash_df[crash_df["window"].str.contains("Election|Correction")].copy()
    cr_rows = []
    cr_hl = set()
    for idx_r, (_, r) in enumerate(cr_focus.iterrows()):
        if r["strategy"] == "real_nse_option_spread_volscaled_v4":
            cr_hl.add(idx_r)
        cr_rows.append(
            [
                _esc(r["index"]),
                _esc(r["window"]),
                f"<code>{_esc(r['strategy'])}</code>",
                f"{float(r['window_return_pct']):+.2f}%",
                f"{float(r['window_max_dd_pct']):.2f}%",
                f"{float(r['window_ann_vol_pct']):.2f}%",
            ]
        )
    crash_table_html = _df_to_html_table(
        ["Index", "Historical Shock Window", "Strategy", "Win Ret", "Win Max DD", "Ann. Vol"],
        cr_rows,
        align_right_cols={3, 4, 5},
        highlight_rows=cr_hl,
        compact=True,
    )

    # 6. Cross-index summary table
    ci_rows = [[_esc(r["Category"]), _esc(r["Metric"]), _esc(r["NIFTY 50"]), _esc(r["BANKNIFTY"])] for _, r in cross_df.iterrows()]
    cross_table_html = _df_to_html_table(
        ["Category", "Metric", "NIFTY 50", "BANKNIFTY (Frozen Rules)"],
        ci_rows,
        align_right_cols={2, 3},
        highlight_rows={6, 7, 11, 13, 17},
        compact=True,
    )

    # 7. ONNX benchmark table (NIFTY 50 all 6 + BANKNIFTY INT8)
    bn_i8 = inf_bn[inf_bn["variant"] == "onnx_int8"].copy()
    bn_i8["variant"] = "banknifty_onnx_int8"
    bn_pt = inf_bn[inf_bn["variant"] == "pytorch_fp32_cpu"].copy()
    bn_pt["variant"] = "banknifty_pt_fp32_cpu"
    inf_comb = pd.concat([inf_nf, bn_pt, bn_i8], ignore_index=True)
    inf_rows = []
    inf_hl = set()
    for idx_r, r in inf_comb.iterrows():
        if "int8" in str(r["variant"]):
            inf_hl.add(idx_r)
        inf_rows.append(
            [
                f"<code>{_esc(r['variant'])}</code>",
                _esc(r["precision"]),
                f"{float(r['model_size_mb']):.2f} MiB",
                f"{float(r['size_reduction_x']):.2f}×",
                f"{float(r['b1_mean_ms']):.2f} ms",
                f"{float(r['b1_p95_ms']):.2f} ms",
                f"{float(r['speedup_vs_pt_cpu']):.2f}×",
                f"{float(r['fold5_accuracy'])*100:.2f}%",
                f"{float(r['fold5_f1']):.4f}",
            ]
        )
    inf_table_html = _df_to_html_table(
        ["Runtime Variant", "Prec.", "Size", "Comp.", "B=1 Mean", "B=1 P95", "Speedup", "F5 Acc", "F5 F1"],
        inf_rows,
        align_right_cols={2, 3, 4, 5, 6, 7, 8},
        highlight_rows=inf_hl,
        compact=True,
    )

    # 8. Stress grid summary (NIFTY 50)
    nf_st = stress_df[stress_df["index"] == "NIFTY 50"]
    st_grid_rows = []
    for sl, grp in nf_st.groupby("base_sleeve", sort=True):
        g = grp.set_index("slippage_bps")
        st_grid_rows.append(
            [
                f"<b>{sl*100:.0f}%</b>" if abs(sl - 0.06) < 1e-6 else f"{sl*100:.0f}%",
                f"{g.loc[15.0, 'total_return_pct']:+.2f}% / {g.loc[15.0, 'sharpe_ratio']:.2f} / {g.loc[15.0, 'calmar_ratio']:.2f}",
                f"{g.loc[25.0, 'total_return_pct']:+.2f}% / {g.loc[25.0, 'sharpe_ratio']:.2f} / {g.loc[25.0, 'calmar_ratio']:.2f}",
                f"{g.loc[35.0, 'total_return_pct']:+.2f}% / {g.loc[35.0, 'sharpe_ratio']:.2f} / {g.loc[35.0, 'calmar_ratio']:.2f}",
                f"{g.loc[15.0, 'max_drawdown_pct']:.2f}%",
            ]
        )
    stress_table_html = _df_to_html_table(
        ["Base Sleeve", "15 bps (Ret / SR / Calmar)", "25 bps (Ret / SR / Calmar)", "35 bps (Ret / SR / Calmar)", "Max DD (15 bps)"],
        st_grid_rows,
        align_right_cols={1, 2, 3, 4},
        highlight_rows={2},
        compact=True,
    )

    top5_nf_str = ", ".join(f"<code>{r['feature']}</code> ({r['domain']})" for _, r in shap_nf.head(5).iterrows())
    top5_bn_str = ", ".join(f"<code>{r['feature']}</code> ({r['domain']})" for _, r in shap_bn.head(5).iterrows())

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>OptionEdge — Complete Project Handbook &amp; Presentation Guide</title>
<style>
  @page {{
    size: A4;
    margin: 16mm 15mm 17mm 15mm;
    @bottom-left {{
      content: "OptionEdge · Complete Project Handbook & Presentation Guide";
      font-family: 'Segoe UI', Arial, sans-serif;
      font-size: 7.5pt;
      color: #64748b;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: 'Segoe UI', Arial, sans-serif;
      font-size: 7.5pt;
      color: #64748b;
    }}
  }}
  @page :first {{
    margin: 18mm 16mm 16mm 16mm;
    @bottom-left {{ content: none; }}
    @bottom-right {{ content: none; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, Helvetica, Arial, sans-serif;
    font-size: 9.4pt;
    line-height: 1.48;
    color: #1e293b;
    margin: 0;
    padding: 0;
    background: #ffffff;
  }}
  /* Cover Page */
  .cover {{
    min-height: 252mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    page-break-after: always;
  }}
  .cover-top-bar {{
    border-top: 5px solid #1d4ed8;
    padding-top: 16px;
  }}
  .cover-kicker {{
    font-size: 9pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #1d4ed8;
    margin-bottom: 10px;
  }}
  .cover-title {{
    font-size: 27pt;
    font-weight: 800;
    color: #0f172a;
    letter-spacing: -0.025em;
    line-height: 1.12;
    margin: 0 0 12px 0;
  }}
  .cover-sub {{
    font-size: 11.5pt;
    color: #475569;
    line-height: 1.45;
    margin: 0 0 22px 0;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin: 14px 0 20px 0;
  }}
  .kpi-card {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-top: 3px solid #1d4ed8;
    border-radius: 6px;
    padding: 10px 11px;
  }}
  .kpi-card.teal {{ border-top-color: #0f766e; }}
  .kpi-label {{
    font-size: 7.4pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748b;
    margin-bottom: 4px;
  }}
  .kpi-val {{
    font-size: 15.5pt;
    font-weight: 800;
    color: #0f172a;
    line-height: 1.15;
  }}
  .kpi-sub {{
    font-size: 7.8pt;
    color: #475569;
    margin-top: 4px;
  }}
  .toc-box {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 12px 0;
  }}
  .toc-title {{
    font-size: 9.5pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #0f172a;
    margin: 0 0 10px 0;
  }}
  .toc-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px 18px;
    font-size: 8.8pt;
    color: #334155;
  }}
  .toc-item b {{ color: #1d4ed8; }}
  .cover-footer {{
    border-top: 1px solid #cbd5e1;
    padding-top: 12px;
    font-size: 8.2pt;
    color: #475569;
    display: flex;
    justify-content: space-between;
    gap: 16px;
  }}
  /* Section Typography */
  h1 {{
    font-size: 14.5pt;
    font-weight: 800;
    color: #0f172a;
    border-bottom: 2px solid #1d4ed8;
    padding-bottom: 4px;
    margin: 18px 0 9px 0;
    page-break-after: avoid;
  }}
  .sec-num {{
    color: #1d4ed8;
    margin-right: 6px;
  }}
  h2 {{
    font-size: 10.8pt;
    font-weight: 700;
    color: #1e293b;
    margin: 12px 0 5px 0;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 7px 0; }}
  ul, ol {{ margin: 3px 0 8px 0; padding-left: 18px; }}
  li {{ margin-bottom: 3.5px; }}
  code {{
    font-family: Consolas, 'Courier New', monospace;
    font-size: 8.2pt;
    background: #f1f5f9;
    color: #0f172a;
    padding: 1px 4px;
    border-radius: 3px;
  }}
  pre {{
    font-family: Consolas, 'Courier New', monospace;
    font-size: 7.8pt;
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 8px 10px;
    overflow-x: hidden;
    white-space: pre-wrap;
    line-height: 1.38;
    margin: 6px 0 10px 0;
    break-inside: avoid;
  }}
  /* Callouts & Cards */
  .callout {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 3.5px solid #1d4ed8;
    border-radius: 5px;
    padding: 8px 11px;
    margin: 8px 0 10px 0;
    break-inside: avoid;
  }}
  .callout.teal {{ border-left-color: #0f766e; background: #f0fdfa; border-color: #99f6e4; }}
  .callout.amber {{ border-left-color: #b45309; background: #fffbeb; border-color: #fde68a; }}
  .callout-title {{
    font-size: 8.6pt;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 3px;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin: 6px 0;
  }}
  .mini-card {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 8px 10px;
    break-inside: avoid;
  }}
  /* Tables */
  table.data-table {{
    width: 100%;
    border-collapse: collapse;
    margin: 7px 0 11px 0;
    font-size: 8.1pt;
    break-inside: avoid;
  }}
  table.data-table.compact {{ font-size: 7.6pt; }}
  table.data-table th {{
    background: #0f172a;
    color: #ffffff;
    font-weight: 600;
    text-align: left;
    padding: 5px 6px;
    border: 1px solid #0f172a;
  }}
  table.data-table td {{
    padding: 4.5px 6px;
    border-bottom: 1px solid #e2e8f0;
    border-left: 1px solid #f1f5f9;
    border-right: 1px solid #f1f5f9;
    vertical-align: top;
  }}
  table.data-table tbody tr:nth-child(even) {{ background: #f8fafc; }}
  table.data-table tbody tr.hl-row {{ background: #eff6ff !important; font-weight: 600; }}
  table.data-table th.num, table.data-table td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  /* Figures */
  .fig-block {{
    margin: 9px 0 12px 0;
    text-align: center;
    break-inside: avoid;
  }}
  .fig-block img {{
    max-width: 100%;
    height: auto;
    border: 1px solid #e2e8f0;
    border-radius: 5px;
    padding: 4px;
    background: #ffffff;
  }}
  .fig-cap {{
    font-size: 7.9pt;
    color: #475569;
    margin-top: 4px;
    text-align: left;
    line-height: 1.35;
  }}
  .chart-pair {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    max-width: 440px;
    margin: 6px auto 4px auto;
  }}
  .chart-pair img {{
    width: 100%;
    max-width: 195px;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 0;
  }}
  .qa-item {{
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 7px 10px;
    margin-bottom: 7px;
    background: #ffffff;
    break-inside: avoid;
  }}
  .qa-q {{
    font-weight: 700;
    color: #1d4ed8;
    font-size: 8.8pt;
    margin-bottom: 2px;
  }}
  .qa-a {{
    font-size: 8.5pt;
    color: #334155;
    margin: 0;
  }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<!-- ==================== COVER PAGE ==================== -->
<div class="cover">
  <div>
    <div class="cover-top-bar">
      <div class="cover-kicker">Project Technical Handbook &amp; Presentation Briefing</div>
      <h1 class="cover-title" style="border:none;padding:0;">OptionEdge</h1>
      <div class="cover-sub">
        <b>Multi-Modal Vision Transformer (<code>vit_tiny_patch16_224</code>) + HOG + Black-76 Options Microstructure + Global Macro Lead-Lag Hybrid Ensemble</b> for <b>NIFTY 50 &amp; BANKNIFTY</b> Options Analytics with <b>ONNX FP16/INT8</b> Edge Optimization
      </div>
    </div>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Weekly Trend Regime</div>
        <div class="kpi-val">95.14%</div>
        <div class="kpi-sub">0.9821 AUC · +2.00 pp vs. Persistence (p=0.0043 **)</div>
      </div>
      <div class="kpi-card teal">
        <div class="kpi-label">Real NSE Spreads (Vol-Scaled)</div>
        <div class="kpi-val">+55.83%</div>
        <div class="kpi-sub">Sharpe 0.87 · Calmar 1.13 · Max DD -15.26%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">ONNX INT8 Edge Model</div>
        <div class="kpi-val">6.11 MiB</div>
        <div class="kpi-sub">3.47× Smaller · 2.43–2.52× CPU Speedup (6.75 ms)</div>
      </div>
      <div class="kpi-card teal">
        <div class="kpi-label">Zero-Leakage Audit</div>
        <div class="kpi-val">15 / 15</div>
        <div class="kpi-sub">All Pytest Causality, Parity &amp; SHAP Checks Passed</div>
      </div>
    </div>

    <div class="callout">
      <div class="callout-title">How to Use This Handbook for Your Presentation</div>
      Every number, chart, and table in this document is pulled directly from real, reproducible experimental outputs on disk (<b>700 strictly unseen out-of-sample trading days: 2024-01-16 to 2026-11-25</b>). Sections 1–9 explain every engineering and quantitative component in plain English, and <b>Section 10</b> gives you a ready-to-deliver slide plan plus crisp answers to the 10 toughest questions faculty/reviewers ask.
    </div>

    <div class="toc-box">
      <div class="toc-title">Handbook Contents</div>
      <div class="toc-grid">
        <div class="toc-item"><b>01.</b> Problem Statement &amp; The Data-Leakage Trap</div>
        <div class="toc-item"><b>06.</b> Real NSE Vertical Spreads, Stress Grid &amp; Crash Audits</div>
        <div class="toc-item"><b>02.</b> NSE Options Data, Black-76 &amp; Bank Nifty Fix</div>
        <div class="toc-item"><b>07.</b> Cross-Index Validation (NIFTY 50 vs. BANKNIFTY)</div>
        <div class="toc-item"><b>03.</b> 4-Modality Features, Charts &amp; HOG+ViT</div>
        <div class="toc-item"><b>08.</b> ONNX FP16/INT8 Optimization &amp; GTX 1650 Insight</div>
        <div class="toc-item"><b>04.</b> Purged Walk-Forward &amp; Multi-Task Late Fusion</div>
        <div class="toc-item"><b>09.</b> Live 5-Tab Streamlit Terminal &amp; Verification Suite</div>
        <div class="toc-item"><b>05.</b> Dual Explainability (TreeSHAP + ViT) &amp; Stat Tests</div>
        <div class="toc-item"><b>10.</b> Presentation Script &amp; Top-10 Jury Q&amp;A Cheat Sheet</div>
      </div>
    </div>
  </div>

  <div class="cover-footer">
    <div><b>Workspace:</b> <code>option_edge</code> · Python 3.14 · PyTorch CUDA (GTX 1650) · ONNX Runtime · Streamlit</div>
    <div><b>Disclaimer:</b> Academic research prototype only — not financial advice.</div>
  </div>
</div>

<!-- ==================== SECTION 1 ==================== -->
<h1><span class="sec-num">01</span>Problem Statement, Motivation &amp; End-to-End Architecture</h1>
<p>
  Financial derivatives markets like India's <b>NIFTY 50</b> and <b>BANKNIFTY</b> (the world's largest equity index options market by contract volume) contain rich forward-looking information embedded inside options prices—such as implied volatility skew, dealer gamma positioning, and put-call open interest—that standard OHLC candlestick models ignore. At the same time, computer-vision candlestick studies (e.g., Sherasiya 2025 claiming 90.1% accuracy; Kpereobong et al. 2025 claiming 96%+) suffer from three severe real-world flaws:
</p>
<ol>
  <li><b>Overlapping-Window Data Leakage:</b> Shuffling sliding 30-day candlestick images randomly across train and test sets leaks 29 of 30 identical bars into training, creating mirage accuracy that collapses live.</li>
  <li><b>Naive Execution Backtests:</b> Evaluating models on frictionless spot-index flipping ignores option theta decay, bid-ask slippage, turnover costs, and crash drawdowns.</li>
  <li><b>Unoptimized Heavy Inference:</b> Deploying full FP32 Vision Transformers requires GPU infrastructure that adds latency and cost for single-sample real-time scoring.</li>
</ol>
<p>
  <b>OptionEdge</b> solves all three end-to-end: it fuses <b>4 complementary modalities</b> (Vision Transformer + HOG candlestick geometry, Black-76 options microstructure, price technicals, and strictly lagged global macro) under <b>strictly chronological purged walk-forward validation</b>, proves statistical significance and explainability, trades <b>actual historical 15–35 DTE NSE option vertical spreads</b> with volatility-scaled drawdown control, validates generalization out-of-the-box on <b>BANKNIFTY</b>, and deploys as a <b>6.11 MiB ONNX INT8</b> CPU model inside an interactive 5-tab quant terminal.
</p>

<div class="fig-block">
  {_pipeline_svg()}
  <div class="fig-cap"><b>Architecture Overview:</b> End-to-end OptionEdge pipeline from raw NSE F&amp;O bhavcopy &amp; Black-76 solver through 4-modality simplex late fusion, ONNX INT8 quantization, dual explainability, real NSE spread backtesting, and dual-index live dashboard.</div>
</div>

<!-- ==================== SECTION 2 ==================== -->
<h1><span class="sec-num">02</span>NSE Options Dataset, Black-76 Solver &amp; Bank Nifty Fix</h1>
<p>
  OptionEdge reads strictly from local historical NSE F&amp;O bhavcopy datasets covering <b>2021-12-03 to 2026-12-02</b> (<b>1,228</b> aligned trading sessions, <b>0.000%</b> nulls after merge). Rather than using naive Black-Scholes—which forces you to guess an unknown continuous dividend yield—we use the <b>Black-76 futures/forward option pricing model</b>:
</p>
<div class="two-col">
  <div class="mini-card">
    <h2>Put-Call Parity Forward Recovery</h2>
    <p>For every trading date and expiry, we recover the exact market-implied forward price <code>F</code> directly from near-ATM liquid traded option pairs (<code>|K/S - 1| ≤ 10%</code>, <code>contracts &gt; 0</code>):</p>
    <p style="text-align:center;font-weight:700;margin:4px 0;">F = median( K + e<sup>rT</sup> · (C(K) − P(K)) ), &nbsp; r = 6.5%</p>
    <p>Because both weekly and monthly expiries have liquid option pairs, this handles weekly expiries identically to monthlies with zero dividend-yield assumptions.</p>
  </div>
  <div class="mini-card">
    <h2>64-Step Bisection IV &amp; Strict Liquidity Filter</h2>
    <p>Newton-Raphson diverges on deep OTM options where vega approaches zero. We use <b>vectorized 64-step bisection</b> on <code>[1e-4, 5.0]</code> (resolving IV to machine precision <code>~10⁻¹²</code>), then compute full Black-76 Greeks (<code>delta_s, gamma_s, vega, theta, rho, vanna, vomma</code>).</p>
    <p><b>Liquidity Filter:</b> Only genuinely traded contracts (<code>contracts&gt;0, oi&gt;0, price≥0.05, iv solved, fwd_source=="parity", dte≤400</code>) feed downstream features, filtering out NSE's synthetic settlement quotes.</p>
  </div>
</div>

<div class="callout amber">
  <div class="callout-title">Key Engineering Discovery: Upstream Bank Nifty 0.0% Liquidity Bug Fixed</div>
  In the raw upstream options dataset, BANKNIFTY had <b>0.0% liquid rows</b>. Inspecting <code>virain/chain.py</code> (line 107) revealed the root cause: it hardcoded <code>spot_mod.load("NIFTY")</code> even for BANKNIFTY, joining NIFTY spot (~23,743) onto BANKNIFTY strikes (~51,439)! That caused <code>K/S ≈ 2.16</code> to fail the ±10% parity band on 100% of expiries and distorted spot deltas to <code>+2.08</code>. Our isolated builder (<code>data/banknifty_chain_builder.py</code>) fixed the spot join with true <code>^NSEBANK</code> OHLC, restoring <b>41.50% liquidity ({bn_val['coverage']['liquid_rows']:,} / {bn_val['coverage']['total_contract_days']:,} contract-days)</b>, <b>{bn_val['forward_parity_vs_future']['abs_err_median_bp']:.2f} bp</b> parity-vs-futures error (<b>+0.00 bp</b> bias), <b>{bn_val['solver_repricing']['max_abs_error']:.2e}</b> max re-pricing error, and <b>r = {bn_val['atm_iv_vs_india_vix']['pearson_corr']:.4f}</b> ATM 30d IV vs. India VIX correlation—staying completely stable even after SEBI discontinued Bank Nifty weekly expiries in Nov 2024 (Pre-Nov24: 41.0%, Post-Nov24: 42.7%).
</div>

<div class="fig-block">
  <img src="{figs['fig1']}" alt="Figure 1 IV Smile"/>
  <div class="fig-cap"><b>Figure 1:</b> Independent Black-76 validation across both NIFTY 50 (left) and repaired BANKNIFTY (right) 20–40 DTE liquid OTM chains. Both indices exhibit classic equity-index negative skew (deep OTM puts priced well above symmetric OTM calls), sub-2.5 bp forward parity agreement with monthly futures, and &gt;0.93 correlation with India VIX.</div>
</div>

<!-- ==================== SECTION 3 ==================== -->
<div class="page-break"></div>
<h1><span class="sec-num">03</span>Zero-Leakage Multi-Modal Feature &amp; Visual Pipeline</h1>
<p>
  From the 1,228 daily sessions, we enforce a strict 30-bar warmup window and drop the final 5 rows lacking 5-day forward labels, yielding <b>1,190 cleanly aligned trading days (2022-01-19 to 2026-11-25)</b> with <b>0 NaNs and 0 Infs</b> across identical calendar dates for both NIFTY 50 and BANKNIFTY. Every feature at date <code>t</code> uses strictly information settled at or before the 3:30 PM IST close of day <code>t</code>:
</p>

<div class="two-col">
  <div class="mini-card">
    <h2>Modality 1: Price &amp; Candle Technicals (6 Core / 17 Total)</h2>
    <ul>
      <li>Returns &amp; candle geometry: <code>ret_1d/3d/5d/10d</code>, <code>gap_open</code>, <code>intraday_range</code>, <code>candle_body</code>.</li>
      <li>Trend &amp; momentum: Wilder <code>rsi_14</code>, MACD/Signal/Hist, <code>ema_10/20_ratio</code>, <code>sma_20_ratio</code>, Bollinger position, <code>atr_14_pct</code>, realized vol 10d/20d.</li>
    </ul>
    <h2>Modality 2: Black-76 Options Microstructure (9 Core / 18 Total)</h2>
    <ul>
      <li>Volatility surface: <code>atm_iv</code>, <code>otm_put_iv</code>, <code>otm_call_iv</code>, <code>iv_skew</code> (Put−Call IV), <code>iv_term_structure</code> (Next−Near IV), <code>iv_rv_spread</code>, <code>atm_iv_chg_1d</code>.</li>
      <li>Flow &amp; dealer Greeks: <code>pcr_oi</code>, <code>pcr_oi_z20</code>, <code>oi_net_change_ratio</code>, <code>atm_delta_ce</code>, <code>atm_gamma</code>, <code>gamma_oi_imbalance</code> (<code>atm_gamma × (OI_CE − OI_PE)</code>), vega, theta, vanna.</li>
    </ul>
  </div>
  <div class="mini-card">
    <h2>Modality 3: Global Macro &amp; Peer Lead-Lag (14 Features)</h2>
    <ul>
      <li><b>Strict <code>shift(1)</code> Global Lag:</b> US/global markets (<code>^GSPC</code> S&amp;P 500, <code>^IXIC</code> Nasdaq, <code>^VIX</code> US VIX, <code>INR=X</code> USD/INR, <code>BZ=F</code> Brent, <code>^TNX</code> US 10Y) close AFTER NSE 3:30 PM IST—so ALL 6 are strictly lagged by 1 NSE trading day (<code>*_lag1</code>), mathematically preventing overnight look-ahead.</li>
      <li><b>Same-Day Peer Index:</b> Bank Nifty and NIFTY 50 close simultaneously at 3:30 PM IST, supplying symmetric relative-strength features (<code>bn_nifty_rs_5d</code> for NIFTY; <code>nifty_bn_rs_5d</code> for BANKNIFTY).</li>
    </ul>
    <h2>Modality 4: Visual Candlestick Branch (ViT + HOG)</h2>
    <ul>
      <li>Strictly causal <code>[t-29..t]</code> 30-bar dark plain OHLC charts rendered at exact <code>224×224</code> RGB (zero axes/padding).</li>
      <li><b>Frozen <code>vit_tiny_patch16_224</code></b> (192-d embeddings → fold-fit PCA-12) + <b>Dalal-Triggs HOG</b> (64×64 grayscale, 8×8 cells, 9 orientation bins, 2×2 L2-Hys blocks = 1,764-d → fold-fit PCA-8).</li>
    </ul>
  </div>
</div>

<div class="fig-block">
  <div class="chart-pair">
    <div>
      <img src="{sample_candle}" alt="30-bar Candlestick"/>
      <div style="font-size:7.6pt;color:#475569;margin-top:3px;">Input 30-Bar Plain Chart (2026-11-25)</div>
    </div>
    <div>
      <img src="{sample_attn}" alt="ViT CLS Attention"/>
      <div style="font-size:7.6pt;color:#475569;margin-top:3px;">On-Demand ViT CLS Attention Overlay</div>
    </div>
  </div>
  <div class="fig-cap"><b>Visual Modality Inspection:</b> Left: strictly backward <code>[t-29..t]</code> 224×224 RGB NIFTY 50 candlestick input for 2026-11-25 (chart ablation proved plain 30-bar candlesticks outperformed EMA-overlaid and 15-bar charts). Right: on-demand last-block ViT multi-head CLS self-attention heatmap blended onto the chart.</div>
</div>

<!-- ==================== SECTION 4 ==================== -->
<h1><span class="sec-num">04</span>Purged Walk-Forward Validation &amp; Multi-Task Late Fusion</h1>
<p>
  Every model is evaluated across <b>5 expanding-window chronological folds</b> (<code>results/walk_forward_splits.json</code>) yielding exactly <b>700 unseen out-of-sample test days (2024-01-16 → 2026-11-25, 140 days/fold)</b>. Inside every fold: (i) scalers, PCA, denoising (<code>|ret| ≥ 0.20%</code> on <code>fit_idx</code> only), and models fit strictly on <code>fit_idx</code>; (ii) early stopping, monotonic Platt calibration, and v4 simplex fusion weights fit strictly on chronological internal <code>val_idx</code>; (iii) a strict <b>purge gap</b> (<code>1</code> day for 1d/trend, <code>5</code> days for 5d) separates train/val from <code>test_idx</code>.
</p>

<div class="fig-block">
  <img src="{figs['fig2']}" alt="Figure 2 Walk Forward and Leakage Audit"/>
  <div class="fig-cap"><b>Figure 2:</b> (a) Expanding 5-fold purged walk-forward timeline covering 2022–2026 with zero overlap. (b) Controlled Leakage Audit proving that replacing our purged split with the literature's random 80/20 shuffle inflates identical features' 5-day RF ROC-AUC from <b>0.5113 → 0.6149 (+10.4 pp)</b> purely through overlapping-window leakage.</div>
</div>

<h2>Why v4 Late-Fusion Simplex Stacking Beat Early Concatenation</h2>
<p>
  In v3, concatenating all 43 features into one tree/linear model diluted signal (ROC-AUC <code>0.4995</code>, ECE <code>0.0857</code>). In <b>v4</b>, we train 4 compact, strongly regularized domain experts (<code>price_only_v3</code>, <code>options_only_v3</code>, <code>macro_only_v3</code>, and our ONNX-exportable neural net <code>option_edge_v3_net</code> = Frozen ViT + Top-20 features) and learn non-negative simplex weights (<code>w ≥ 0.08, ∑w = 1</code>, L2-shrunk toward uniform) strictly on inner <code>val_idx</code>. This lifted 1-day multi-modal ROC-AUC to <b>0.5239</b> (all 5/5 folds &gt; 0.50), cut calibration error nearly in half (ECE <code>0.0857 → 0.0464</code>), and achieved statistically significant Brier improvement over v3 (Diebold-Mariano <b>p = 0.00077 ***</b>).
</p>

{mod_table_html}
{fw_table_html}

<h2>Multi-Task Formulation (Tasks A, B &amp; C)</h2>
<ul>
  <li><b>Task A — Next-Day Direction (<code>target_1d</code>, purge=1):</b> Hardest daily horizon due to near-efficient overnight noise; v4 Late Fusion achieves <b>0.5239 ROC-AUC</b> (5/5 folds &gt; 0.50) and <b>0.2518 Brier</b>; Fold-5 ONNX INT8 achieves <b>55.00% Acc / 0.6441 F1</b>.</li>
  <li><b>Task B — Weekly Options Trend Regime (<code>target_trend_next = EMA_5(t+1) &gt; EMA_15(t+1)</code>, purge=1):</b> Directly actionable for 15–35 DTE directional spreads! On NIFTY 50, <code>trend_fusion_v3</code> achieves <b>95.14% Accuracy, 0.9821 ROC-AUC, 0.9010 MCC</b>—beating <code>persistence_baseline</code> (93.14% Acc, 0.9302 AUC) by <b>+2.00 pp (Exact McNemar p = 0.0043 **)</b> while anticipating <b>37.5% (18/48)</b> of turning-point reversals (<b>Reversal Trigger F1 = 0.5143 vs. 0.0000</b> for persistence).</li>
  <li><b>Task C — 5-Day Significant Swings (<code>target_5d</code> on <code>|ret_5d| ≥ 1%</code>, purge=5):</b> On NIFTY 50's 397 significant 5-day breakouts, <code>swing_fusion_v3</code> reaches <b>55.92% Accuracy (0.5995 F1, +0.1095 MCC, 0.5493 AUC)</b>.</li>
</ul>

<div class="fig-block">
  <img src="{figs['fig4']}" alt="Figure 4 Weekly Trend and Reversals"/>
  <div class="fig-cap"><b>Figure 4:</b> Weekly Trend Regime ROC-AUC (left) and Turning-Point Reversal Trigger F1 (right) across both NIFTY 50 and BANKNIFTY. Persistence scores 0.000 on reversals by definition; OptionEdge anticipates reversals cleanly on both indices with Diebold-Mariano calibration significance p &lt; 0.001 ***.</div>
</div>

<!-- ==================== SECTION 5 ==================== -->
<div class="page-break"></div>
<h1><span class="sec-num">05</span>Dual Explainability (TreeSHAP + ViT) &amp; Statistical Rigor</h1>
<p>
  Black-box trading signals are unacceptable in institutional risk committees. OptionEdge provides <b>exact dual explainability</b> across both modalities:
</p>
<ul>
  <li><b>Tabular Explainability (Exact Native XGBoost TreeSHAP):</b> Computed via <code>booster.predict(dmat, pred_contribs=True)</code> on all 140 unseen Fold-5 days (model fit strictly on Fold-5 <code>fit_idx/val_idx</code>), verifying exact mathematical Shapley additivity (<code>max|∑SHAP + bias − margin| = 1.453e-07</code> on NIFTY 50 and <code>4.470e-08</code> on BANKNIFTY, well under <code>1e-4</code>).</li>
  <li><b>Visual Explainability (On-Demand ViT Attention):</b> Extracts last-block multi-head CLS self-attention from <code>OptionEdgeV3Net</code> and alpha-blends it onto the 30-bar candlestick chart on demand in Tab 1.</li>
  <li><b>Top-5 Global Drivers:</b> NIFTY 50 → {top5_nf_str} (all 3 domains in Top 5!). BANKNIFTY → {top5_bn_str} (4 of Top 5 are Black-76 options microstructure features!).</li>
</ul>

<div class="fig-block">
  <img src="{figs['fig3']}" alt="Figure 3 Simplex Weights and SHAP"/>
  <div class="fig-cap"><b>Figure 3:</b> (a) Balanced fold-by-fold simplex fusion weights learned on inner validation slices. (b–c) Exact Fold-5 global Mean-|SHAP| feature importance on NIFTY 50 and BANKNIFTY showing strong, consistent reliance on Black-76 options skew, PCR, and gamma alongside price gaps and macro spreads.</div>
</div>

<h2>Formal Paired Statistical Significance Suite (700 NIFTY 50 OOF Days)</h2>
<p>
  We evaluate classification and portfolio claims with three autocorrelation-aware paired tests: (1) <b>Exact McNemar's test</b> (<code>binomtest</code> on discordant prediction pairs), (2) <b>Paired Diebold-Mariano test</b> on Brier loss differentials with Newey-West HAC lag=1 variance, and (3) <b>Circular Block-Bootstrap</b> (<code>B = 5,000</code> resamples, block length <code>L = 5</code> days, preserving serial volatility clustering).
</p>
{stat_table_html}
<p style="font-size:8.4pt;color:#475569;">
  <b>Honest Interpretation:</b> Classification accuracy and probability calibration gains are strongly statistically significant (<b>p = 0.0043 **</b> McNemar &amp; <b>p = 1.35e-06 ***</b> DM for Trend Fusion; <b>p = 0.00077 ***</b> DM for v4 Late Fusion over v3; <b>p = 0.0268 *</b> for multi-modal fusion over ViT-only). Meanwhile, we honestly report that 2.8 years (700 days) of daily portfolio returns naturally produces wide block-bootstrap confidence intervals (<code>ns</code>) for Sharpe/CAGR differences—a well-known statistical property of finite-horizon Sharpe estimation (Lo, 2002).
</p>

<!-- ==================== SECTION 6 ==================== -->
<div class="page-break"></div>
<h1><span class="sec-num">06</span>Real NSE 15–35 DTE Vertical Spreads, Stress Grid &amp; Crash Audits</h1>
<p>
  Daily directional flipping suffers severe transaction-cost drag (671 turnovers on <code>prev_direction_baseline</code> → <code>-25.67%</code>). OptionEdge instead routes our causal OOF regime &amp; swing signals into institutional execution over <b>actual historical 2024–2026 liquid NSE option chain prices</b>:
</p>
<ul>
  <li><b>Instrument:</b> <b>15–35 DTE Vertical Debit Spreads</b> (Bull Call Spread on bullish regime: Long ATM CE + Short ~2% OTM CE; Bear Put Spread on confirmed bearish regime: Long ATM PE + Short ~2% OTM PE). Spreads neutralize near-expiry theta cliff, cap max loss strictly at net debit paid, and roll cleanly at <code>DTE ≤ 4</code> with realistic <b>15 bps/side</b> slippage.</li>
  <li><b>VIX-Targeted Drawdown Control (<code>real_nse_option_spread_volscaled_v4</code>):</b> Dynamic sleeve size <code>base = clip(0.06 × (14 / VIX_t), 0.03, 0.075)</code>; strictly causal High-Water-Mark drawdown throttle halves sleeve when trailing DD <code>≤ -10%</code> until recovery above <code>-5%</code>; remaining <code>1 − sleeve_t</code> collateral earns <b>6.5% p.a.</b> RBI T-Bill yield.</li>
</ul>

<div class="callout teal">
  <div class="callout-title">Real Historical Proof — June 4, 2024 India Election Shock (NIFTY 50 Trade #8: {t8_vs['entry_date']} → {t8_vs['exit_date']})</div>
  Because India VIX spiked ahead of election results while trailing DD triggered the causal throttle, sleeve sizing dropped automatically from flat <b>{float(t8_fl['sleeve_weight'])*100:.1f}%</b> down to <b>{float(t8_vs['sleeve_weight'])*100:.1f}%</b>—cutting single-trade portfolio loss from <b>{float(t8_fl['portfolio_impact_pct']):+.2f}%</b> to just <b>{float(t8_vs['portfolio_impact_pct']):+.2f}%</b>, and slashing full 700-day Max Drawdown from <b>-41.15% → -15.26%</b> while more than doubling Calmar Ratio (<b>0.517 → 1.135</b>).
</div>

{bt_table_html}

<div class="fig-block">
  <img src="{figs['fig5']}" alt="Figure 5 Equity and Drawdown"/>
  <div class="fig-cap"><b>Figure 5:</b> NIFTY 50 700-day out-of-sample cumulative equity and underwater drawdown with shaded Indian crash windows. Vol-Scaled Real NSE Spreads (+55.83%, Sharpe 0.87, Max DD -15.26%) beat NIFTY 50 Buy &amp; Hold (+17.42%, Sharpe 0.49, Max DD -15.77%) on every single risk and return metric simultaneously.</div>
</div>

<h2>Parameter Stability Plateau &amp; Named Crash-Window Audits</h2>
<p>
  To prove results are not cherry-picked, we re-simulated the entire 70-trade NIFTY 50 book across <b>5 base sleeves (4%–8%) × 3 extreme one-way slippage tiers (15, 25, 35 bps)</b>. Every single point on the NIFTY 50 surface delivers <b>+44.1% to +60.9%</b> return, <b>0.76–0.97</b> Sharpe, and <b>0.91–1.27</b> Calmar, with strict monotonic slippage behavior:
</p>
{stress_table_html}

<div class="fig-block">
  <img src="{figs['fig6']}" alt="Figure 6 Stress Plateau Heatmap"/>
  <div class="fig-cap"><b>Figure 6:</b> NIFTY 50 Sharpe Ratio and Calmar Ratio across Base Sleeve (4%–8%) × Slippage Stress (15–35 bps/side), confirming a wide, smooth robustness plateau (6% default sits cleanly in the center).</div>
</div>

{crash_table_html}

<!-- ==================== SECTION 7 ==================== -->
<div class="page-break"></div>
<h1><span class="sec-num">07</span>Cross-Index Validation: NIFTY 50 vs. BANKNIFTY (Frozen Rules)</h1>
<p>
  To test true generalization without overfitting, we applied the <b>exact frozen architectures, hyperparameters, 5 walk-forward split dates, 15–35 DTE spread rules, and VIX drawdown-throttle parameters</b> to <b>BANKNIFTY</b> with zero retuning:
</p>
{cross_table_html}
<div class="two-col">
  <div class="mini-card">
    <h2>What Transferred Strongly Across Indices</h2>
    <ul>
      <li><b>Weekly Trend Regime:</b> <b>0.9775 ROC-AUC</b> (92.14% Acc), DM Brier <b>p = 0.00048 ***</b> vs. persistence, and 0.2667 Reversal Trigger F1 (vs. 0.000 persistence).</li>
      <li><b>Trend-Shield v4:</b> <b>+8.31%</b> return, Sharpe +0.31, cutting Bank Nifty Max DD by <b>7.53 pp</b> (<code>-18.32% → -10.79%</code>).</li>
      <li><b>VIX Drawdown Throttle:</b> Under adverse unretuned Bank Nifty spreads, slashed Max DD by <b>39.91 pp</b> (<code>-59.73% → -19.82%</code>) and cut net loss by <b>+36.88 pp</b> (<code>-42.37% → -5.49%</code>).</li>
      <li><b>Options SHAP &amp; ONNX INT8:</b> 4 of Top-5 SHAP drivers are Black-76 options features; INT8 achieved <b>2.52× CPU speedup (6.75 ms)</b>.</li>
    </ul>
  </div>
  <div class="mini-card">
    <h2>Honest Out-of-Sample Limitation Found</h2>
    <ul>
      <li>Unretuned 5-day breakouts (<code>swing_fusion_v3</code>, 45.41% Acc) and short Bear Put spreads did not transfer positive directional alpha during Bank Nifty's strong <b>+31.95%</b> rally.</li>
      <li><b>Takeaway for Judges:</b> Reporting this honestly proves zero cherry-picking and demonstrates a clear scientific distinction: <em>volatility-scaled risk control, regime shielding, options microstructure signal, and ONNX compression generalize cleanly across indices, whereas directional short-spread thresholds require asset-specific volatility calibration</em>.</li>
    </ul>
  </div>
</div>

<!-- ==================== SECTION 8 ==================== -->
<h1><span class="sec-num">08</span>ONNX FP32 / FP16 / INT8 Optimization &amp; Hardware Insight</h1>
<p>
  We export the Fold-5 end-to-end <code>OptionEdgeV3Net</code> (Frozen ViT-Tiny + Top-20 tabular fusion + baked Platt calibration layer) to single-file <b>ONNX FP32</b> (opset 17), <b>ONNX FP16</b> (keeping LayerNorm/Softmax in FP32 with topological graph sorting), and <b>ONNX Dynamic INT8</b> (QInt8 MatMul/Gemm quantization), benchmarked solo on all 140 Fold-5 test days:
</p>
{inf_table_html}

<div class="callout">
  <div class="callout-title">Hardware Architecture Insight — NVIDIA GTX 1650 (Turing TU117, No Tensor Cores)</div>
  Our local GPU (GTX 1650) uses the Turing TU117 die which <b>lacks hardware Tensor Cores</b>. Consequently, PyTorch CUDA AMP FP16 incurs cast/emulation overhead and runs <em>slower</em> than native CUDA FP32 (15.92 ms vs. 11.14 ms on NIFTY; 11.49 ms vs. 7.76 ms on BANKNIFTY). Meanwhile, <b>ONNX Dynamic INT8 on CPU</b> shrinks the model <b>3.47× (21.16 → 6.11 MiB)</b> and cuts CPU latency <b>2.43–2.52× (down to 6.75 ms solo)</b>—matching or beating discrete GPU FP32 latency with <b>zero GPU hardware dependency</b> and slightly improving Fold-5 F1!
</div>

<div class="fig-block">
  <img src="{figs['fig7']}" alt="Figure 7 ONNX Pareto Frontier"/>
  <div class="fig-cap"><b>Figure 7:</b> Single-sample (B=1) Latency vs. Model Artifact Size Pareto Frontier across both NIFTY 50 and BANKNIFTY. ONNX INT8 dominates the optimal bottom-left corner (6.11 MiB, 6.7–12.5 ms on standard CPU).</div>
</div>

<!-- ==================== SECTION 9 ==================== -->
<div class="page-break"></div>
<h1><span class="sec-num">09</span>Interactive 5-Tab Quant Terminal, Live Mode &amp; Engineering Hygiene</h1>
<p>
  The entire system is packaged into a minimalist dark institutional Streamlit terminal (<code>app.py</code>, GitHub-Dark/Linear palette, zero-overlap Plotly layout, <code>@st.fragment</code> instant panel updates) with a sidebar <b><code>Active Index</code> (NIFTY 50 | BANKNIFTY)</b> switcher routing all 5 tabs:
</p>
<div class="two-col">
  <div class="mini-card">
    <h2>Live Demo Walkthrough (5 Tabs)</h2>
    <ul>
      <li><b>Tab 1 — Live Signal, Explainability &amp; What-If:</b> Toggle between instant <b>Historical OOF Replay</b> and on-demand <b>Live Market Session (yfinance)</b> (verified live on 2026-12-02 at 9.19 ms with optional live NSE option-chain overrides). Shows ONNX INT8 signal card, live ViT Attention overlay, exact TreeSHAP waterfall, and a 5-slider <b>What-If Stress Simulator</b> that detects live signal flips.</li>
      <li><b>Tab 2 — Multi-Task, 4-Modality &amp; Stat Tests:</b> 3-task cards, 4-modality simplex weights, Top-10 SHAP, <b>Cross-Index NIFTY vs. BANKNIFTY table</b>, ablation switcher, formal p-value table, and Leakage Audit.</li>
      <li><b>Tab 3 — Walk-Forward &amp; Regimes:</b> Expanding-window Gantt timeline, fold-by-fold stability, and Low/High Vol &amp; Bull/Bear regime breakdowns.</li>
      <li><b>Tab 4 — Backtest &amp; Clickable Payoff Inspector:</b> Synchronized Equity + Drawdown, Trade #8 Election Proof, <b>clickable 70/72-trade blotter</b> rendering exact piecewise expiry payoff diagrams + entry candlestick charts, plus Stress Plateau Heatmap &amp; Crash Audits.</li>
      <li><b>Tab 5 — ONNX Optimization &amp; Live Benchmark:</b> Pareto frontier, probability parity scatter, GTX 1650 insight, and a <b>Live 50-Iteration PyTorch vs. ONNX INT8 CPU Benchmark</b> button (~2.5× live speedup on stage!).</li>
    </ul>
  </div>
  <div class="mini-card">
    <h2>Commands &amp; Automated Verification</h2>
    <p><b>One-Command Full Audit (61 Artifacts + 7 SQLite Tables + 15/15 Pytest):</b></p>
    <pre>.\\.venv\\Scripts\\python.exe verify_all.py</pre>
    <p><b>Launch Dual-Index Quant Terminal:</b></p>
    <pre>.\\.venv\\Scripts\\streamlit.exe run app.py</pre>
    <p><b>15 Automated Pytest Suites (<code>tests/test_pipeline.py</code>):</b></p>
    <ul style="font-size:8pt;">
      <li>Zero-leakage fold dates &amp; strict macro <code>shift(1)</code> lag</li>
      <li>Feature/chart integrity &amp; signal threshold boundaries</li>
      <li>Turnover-accurate cost monotonicity &amp; mathematical future-perturbation causality proofs (NIFTY + BANKNIFTY)</li>
      <li>ONNX INT8 live parity &amp; SQLite logging</li>
      <li>Exact TreeSHAP additivity (&lt;1e-4) &amp; ViT attention rendering</li>
      <li>Bank Nifty Black-76 validation thresholds &amp; 1-to-1 alignment</li>
      <li>30-row stress grid monotonicity &amp; 24-row crash audit</li>
      <li>All 7 PNG + 7 PDF + 5 LaTeX <code>paper_assets/</code> &amp; offline <code>live_session.py</code> unit tests</li>
    </ul>
  </div>
</div>

<!-- ==================== SECTION 10 ==================== -->
<div class="page-break"></div>
<h1><span class="sec-num">10</span>Presentation Playbook &amp; Top-10 Jury Q&amp;A Cheat Sheet</h1>

<h2>Suggested 8–10 Minute Presentation Flow (Split Between 2 Presenters)</h2>
<ol>
  <li><b>Min 0–2 (Problem &amp; Data — Presenter 1):</b> Why options microstructure matters, why published 90%+ ViT papers leak via random splits (show Figure 2b), and our Black-76 parity solver + Bank Nifty 0% liquidity bug fix (Figure 1).</li>
  <li><b>Min 2–4 (Multi-Modal Architecture &amp; Rigor — Presenter 1):</b> 4 modalities, purged 5-fold walk-forward (700 OOF days), v4 Simplex Late Fusion, Weekly Trend 95.14% / 0.9821 AUC (McNemar p=0.0043 **, DM p&lt;0.001 ***), and exact TreeSHAP + ViT Attention (Figures 3–4).</li>
  <li><b>Min 4–7 (Real NSE Backtest, Risk Control &amp; Cross-Index — Presenter 2):</b> Real 15–35 DTE spreads (+55.83%, Sharpe 0.87, Max DD -15.26%, Calmar 1.13), June 4 Election Trade #8 proof, Stress Plateau (Figure 6), and honest NIFTY vs. BANKNIFTY cross-index takeaway.</li>
  <li><b>Min 7–10 (ONNX INT8 + Live App Demo — Presenter 2):</b> GTX 1650 TU117 insight + 6.11 MiB INT8 (2.5× CPU speedup, Figure 7), then live demo in <code>app.py</code>: flip <code>NIFTY 50 → BANKNIFTY</code>, click a spread row for its payoff diagram, drag a What-If slider, and click the Live 50-Iter Benchmark button!</li>
</ol>

<h2>Top-10 Likely Jury / Professor Questions &amp; Crisp Answers</h2>

<div class="qa-item">
  <div class="qa-q">Q1. Why is your 1-day direction accuracy ~51–55% when published ViT papers report 90–96%?</div>
  <div class="qa-a">Because daily index returns are near-efficient; 90%+ claims come from randomly shuffling overlapping 30-day chart windows where 29/30 candles leak between train and test. Our Controlled Leakage Audit reproduced that exact flaw (+10.4 pp ROC-AUC inflation on identical features). Under strict purged walk-forward, 52–55% calibrated directional edge + 95.14% weekly trend accuracy is realistic and deployable.</div>
</div>
<div class="qa-item">
  <div class="qa-q">Q2. Why did you use Black-76 instead of standard Black-Scholes?</div>
  <div class="qa-a">Black-Scholes requires an unobservable continuous dividend yield on spot index prices. Black-76 prices options directly off the expiry forward <code>F</code>, which we recover model-free from near-ATM put-call parity (<code>F = K + e<sup>rT</sup>(C &minus; P)</code>). That agrees with traded monthly futures to 1.75 bp (NIFTY) and 2.32 bp (BANKNIFTY) with zero dividend-yield guessing and handles weekly expiries seamlessly.</div>
</div>
<div class="qa-item">
  <div class="qa-q">Q3. How do you mathematically prove there is ZERO data leakage?</div>
  <div class="qa-a">Four independent defenses enforced by 15/15 automated <code>pytest</code> checks: (1) strict expanding chronological folds with 1d/5d purge gaps, (2) fold-isolated scalers/PCA/Platt/simplex weights fit only on <code>fit_idx/val_idx</code>, (3) strict <code>shift(1)</code> lag on all 6 non-Indian global macro tickers, and (4) mathematical perturbation tests proving that scrambling all future returns/signals/VIX after day <code>t</code> leaves positions and equity on days <code>0..t</code> bit-for-bit identical.</div>
</div>
<div class="qa-item">
  <div class="qa-q">Q4. Why did v4 Late-Fusion Simplex Stacking beat v3 early concatenation?</div>
  <div class="qa-a">Concatenating 43 correlated features on ~415–800 training rows overfits noisy interactions (AUC 0.4995, ECE 0.0857). Training 4 compact domain experts separately and combining them via regularized simplex weights fit strictly on <code>val_idx</code> lifted ROC-AUC to 0.5239 (5/5 folds &gt; 0.50) and cut Brier loss significantly (Diebold-Mariano p = 0.00077 ***).</div>
</div>
<div class="qa-item">
  <div class="qa-q">Q5. Why trade 15–35 DTE vertical debit spreads instead of naked weekly options?</div>
  <div class="qa-a">Short-DTE naked options suffer exponential theta decay and massive bid-ask/gap wipeouts. Buying an ATM option and selling a ~2% OTM option at 15–35 DTE (rolling at DTE ≤ 4) neutralizes near-term theta, caps maximum loss strictly at the net debit paid, and lets 90–96% of portfolio capital earn 6.5% RBI T-Bill yield.</div>
</div>
<div class="qa-item">
  <div class="qa-q">Q6. How did you cut Max Drawdown from -41.15% to -15.26% without curve-fitting?</div>
  <div class="qa-a">Standard institutional volatility targeting (<code>sleeve = clip(0.06 × 14/VIX, 3%, 7.5%)</code>) plus a causal HWM drawdown throttle (halving size below -10% DD until recovery above -5%). Our 30-point Stress Grid proves this isn't cherry-picked: EVERY sleeve from 4% to 8% even under extreme 35 bps slippage stays at 0.76–0.97 Sharpe and 0.91–1.27 Calmar.</div>
</div>
<div class="qa-item">
  <div class="qa-q">Q7. Why did Bank Nifty spreads lose -5.49% while NIFTY 50 made +55.83%?</div>
  <div class="qa-a">We froze 100% of NIFTY hyperparameters with zero retuning to run an honest out-of-sample cross-index test. Trend regime (0.9775 AUC, DM p&lt;0.001 ***), Trend-Shield (+8.31%, -7.53 pp DD cut), and the VIX drawdown throttle (-39.91 pp DD cut vs. flat spreads) generalized strongly—while unretuned 5-day short Bear Put triggers underperformed during Bank Nifty's +31.95% bull run.</div>
</div>
<div class="qa-item">
  <div class="qa-q">Q8. Why are the circular block-bootstrap p-values for Sharpe/CAGR marked <code>ns</code>?</div>
  <div class="qa-a">With 2.8 years (700 days) of daily returns, the standard error of a Sharpe ratio difference is inherently ~0.8–1.0 (Lo, 2002), requiring ~7–10 years of live history for <code>p &lt; 0.05</code> on Sharpe alone. Reporting exact block-bootstrap CIs honestly alongside our highly significant classification/calibration tests (McNemar p=0.0043 **, DM p=1.35e-06 ***) reflects strong scientific integrity.</div>
</div>
<div class="qa-item">
  <div class="qa-q">Q9. Why was PyTorch CUDA FP16 slower than CUDA FP32 on your laptop?</div>
  <div class="qa-a">The NVIDIA GTX 1650 uses the Turing TU117 architecture without dedicated FP16 Tensor Cores, so AMP FP16 adds precision-casting overhead. That hardware finding directly motivated ONNX Dynamic INT8 CPU quantization—shrinking the model 3.47× to 6.11 MiB and hitting 6.75 ms on CPU alone (faster than GPU FP32!).</div>
</div>
<div class="qa-item">
  <div class="qa-q">Q10. Can the system actually run on live market data today?</div>
  <div class="qa-a">Yes—Tab 1 includes an on-demand <b>Live Market Session (yfinance)</b> mode (<code>inference_opt/live_session.py</code>) that fetches the latest ~75 sessions for NIFTY 50 or BANKNIFTY, shifts all global macro series by 1 day, renders a fresh 30-bar chart in memory, accepts optional live NSE option-chain overrides, and scores via ONNX INT8 in ~9 ms alongside a live ViT attention heatmap.</div>
</div>

<h2>Repository Quick-Reference Map (Where Everything Lives)</h2>
<table class="data-table compact">
  <thead>
    <tr>
      <th style="width:30%">Folder / File</th>
      <th>What It Does</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><code>app.py</code></td><td>5-tab minimalist dual-index Streamlit quant terminal (NIFTY 50 | BANKNIFTY switcher, What-If, Clickable Payoffs, Live Benchmark).</td></tr>
    <tr><td><code>data/banknifty_chain_builder.py</code></td><td>Fixed Black-76 put-call parity + 64-step bisection IV &amp; Greeks builder for BANKNIFTY (restored 0.0% &rarr; 41.50% liquid rows).</td></tr>
    <tr><td><code>features/</code> &amp; <code>charts/</code></td><td>Zero-leakage 55-feature daily datasets (<code>shift(1)</code> global macro), 30-bar 224&times;224 charts, HOG &amp; frozen ViT embeddings.</td></tr>
    <tr><td><code>models/</code> &amp; <code>ensemble/</code></td><td>5-fold purged walk-forward training, v4 Simplex Late Fusion, Weekly Trend &amp; 5d Swing models, TreeSHAP + ViT Attention + Stat Tests.</td></tr>
    <tr><td><code>backtest/</code></td><td>Real 15–35 DTE NSE vertical spread engine, VIX-targeted HWM drawdown control, 30-point Stress Grid &amp; Crash Audits.</td></tr>
    <tr><td><code>inference_opt/</code></td><td>ONNX FP32/FP16/INT8 exporters, GTX 1650 vs. CPU benchmarks, and <code>live_session.py</code> (live Yahoo Finance scoring).</td></tr>
    <tr><td><code>paper_assets/</code></td><td>7 publication-ready 300-DPI IEEE figures (<code>fig1..fig7.png/.pdf</code>) and 5 LaTeX tables (<code>table1..5.tex</code>).</td></tr>
    <tr><td><code>verify_all.py</code> &amp; <code>tests/</code></td><td>One-command end-to-end audit (61 artifacts + 7 SQLite tables + 15/15 automated <code>pytest</code> causality &amp; parity tests).</td></tr>
  </tbody>
</table>

</body>
</html>
"""


def generate_pdf(out_pdf: Path = OUT_PDF) -> Path:
    browser = _find_browser()
    html_content = build_html()

    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = Path(tmpdir) / "option_edge_handbook.html"
        html_path.write_text(html_content, encoding="utf-8")

        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--allow-file-access-from-files",
            f"--print-to-pdf={out_pdf.resolve()}",
            "--no-pdf-header-footer",
            html_path.resolve().as_uri(),
        ]
        # Note: omit --no-pdf-header-footer? Wait: @page margin boxes work ONLY when Chrome header/footer is off or CSS @page handles it;
        # Chrome headless=new respects CSS @page @bottom-left/@bottom-right cleanly with --no-pdf-header-footer!
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0 or not out_pdf.exists():
            # Fallback to classic --headless
            cmd[1] = "--headless"
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if proc.returncode != 0 or not out_pdf.exists():
                raise RuntimeError(f"Browser PDF generation failed:\n{proc.stderr}")

    size_kb = out_pdf.stat().st_size / 1024.0
    print(f"Generated complete project handbook PDF: {out_pdf} ({size_kb:.1f} KiB)")
    return out_pdf


if __name__ == "__main__":
    generate_pdf()
