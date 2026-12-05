"""Generate OptionEdge_Sponsored_Project_Proof_of_Work.pdf (~22-24 pages, A4 academic report).

Reads verified metrics directly from results/ CSV/Parquet artifacts and embeds high-DPI
white-background figures from paper_assets/figures/ and figure_6_1_architecture.png.
Checks proof_screenshots/ for sponsor proof images and inserts clean dashed placeholder
boxes wherever screenshots/letters have not yet been supplied.
"""
from __future__ import annotations

import base64
import html
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "paper_assets" / "figures"
PROOF_DIR = ROOT / "proof_screenshots"
OUT_PDF = ROOT / "OptionEdge_Sponsored_Project_Proof_of_Work.pdf"

# Exact Project Metadata
META = {
    "institution": "Vishwakarma Institute of Technology, Pune",
    "department": "Department of Artificial Intelligence and Data Science",
    "academic_year": "2026–27",
    "doc_header": "SPONSORED PROJECT — Proof of Work Document",
    "project_title": "OptionEdge",
    "subtitle": "A Multi-Modal AI Research Terminal for Indian Index Options (NIFTY 50 & BANKNIFTY)",
    "group_no": "TY_G_01",
    "guide": "Dr. Gopal Upadhye",
    "company": "SingleCore Labs",
    "mentor_name": "Manav Sutar",
    "mentor_email": "sutarmanav557@gmail.com",
    "domain": "Quantitative Finance / Multi-Modal Deep Learning & Options Microstructure",
    "github_url": "[GITHUB_REPO_URL]",
    "demo_url": "https://drive.google.com/drive/folders/1ed52T9ya49sQhaSMEzfYLq2gjOoE4S-h?usp=sharing",
    "team": [
        (1, "Tanay Agrawal"),
        (2, "Mohit Agrawal"),
        (3, "Ayush Bagde"),
        (4, "Vibhav Bagade"),
        (5, "Shreyash Bhandare"),
    ],
}


def _find_browser() -> str:
    for c in [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]:
        if Path(c).exists():
            return c
    raise FileNotFoundError("No Chromium/Edge browser found for HTML->PDF compilation.")


def _b64_img(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _esc(val: object) -> str:
    return html.escape(str(val))


def _proof_box(filename: str, label: str, fig_num: str, caption: str, tall: bool = False) -> str:
    """Embed proof_screenshots/<filename> if present, else render a crisp dashed placeholder."""
    img_path = PROOF_DIR / filename
    if img_path.exists():
        b64 = _b64_img(img_path)
        cls = "fig-box full-letter" if tall else "fig-box"
        return f"""
        <div class="{cls}">
          <img src="{b64}" alt="{_esc(label)}">
          <div class="fig-cap"><b>{_esc(fig_num)}:</b> {_esc(caption)}</div>
        </div>
        """
    box_cls = "placeholder-box tall-placeholder" if tall else "placeholder-box"
    return f"""
    <div class="fig-box">
      <div class="{box_cls}">
        <div class="ph-title">[ Insert {_esc(label)} here — Delete this box after pasting ]</div>
        <div class="ph-sub">Expected optional path: <code>proof_screenshots/{_esc(filename)}</code></div>
      </div>
      <div class="fig-cap"><b>{_esc(fig_num)}:</b> {_esc(caption)}</div>
    </div>
    """


def _load_verified_tables() -> dict:
    """Load exact verified metrics directly from repo results/ artifacts."""
    ablation = pd.read_csv(RES_DIR / "modality_ablation_v3.csv")
    weights = pd.read_csv(RES_DIR / "modality_fusion_weights_v4.csv")
    stat_tests = pd.read_csv(RES_DIR / "statistical_tests.csv")
    bt_sum = pd.read_csv(RES_DIR / "backtest_summary.csv")
    crash = pd.read_csv(RES_DIR / "crash_window_audit.csv")
    cross = pd.read_csv(RES_DIR / "cross_index_summary.csv")
    stress = pd.read_csv(RES_DIR / "stress_test_grid.csv")
    onnx_nf = pd.read_csv(RES_DIR / "inference_benchmark.csv")
    onnx_bn = pd.read_csv(RES_DIR / "banknifty" / "inference_benchmark.csv")
    trend_nf = pd.read_csv(RES_DIR / "trend_regime_metrics.csv")
    breakout_nf = pd.read_csv(RES_DIR / "breakout_metrics.csv")
    shap_nf = pd.read_csv(RES_DIR / "shap_global_importance.csv")

    f5_nf = pd.read_parquet(RES_DIR / "fold5_quantized_predictions.parquet")
    f5_bn = pd.read_parquet(RES_DIR / "banknifty" / "fold5_quantized_predictions.parquet")
    parity_r_nf = float(np.corrcoef(f5_nf["prob_pytorch_fp32_cpu"], f5_nf["prob_onnx_int8"])[0, 1])
    parity_r_bn = float(np.corrcoef(f5_bn["prob_pytorch_fp32_cpu"], f5_bn["prob_onnx_int8"])[0, 1])

    return {
        "ablation": ablation,
        "weights": weights,
        "stat_tests": stat_tests,
        "bt_sum": bt_sum,
        "crash": crash,
        "cross": cross,
        "stress": stress,
        "onnx_nf": onnx_nf,
        "onnx_bn": onnx_bn,
        "trend_nf": trend_nf,
        "breakout_nf": breakout_nf,
        "shap_nf": shap_nf,
        "parity_r_nf": parity_r_nf,
        "parity_r_bn": parity_r_bn,
    }


def _fmt_p(val: float) -> str:
    if val < 1e-3:
        return f"{val:.2e}"
    return f"{val:.4f}"


def build_html() -> str:
    d = _load_verified_tables()

    # Pre-encode crisp white-background figures
    fig_arch = _b64_img(ROOT / "figure_6_1_architecture.png")
    fig_iv = _b64_img(FIG_DIR / "fig1_iv_smile_cross_index.png")
    fig_wf = _b64_img(FIG_DIR / "fig2_walk_forward_leakage.png")
    fig_shap = _b64_img(FIG_DIR / "fig3_modality_weights_and_shap.png")
    fig_trend = _b64_img(FIG_DIR / "fig4_trend_and_ablation.png")
    fig_eq = _b64_img(FIG_DIR / "fig5_equity_drawdown_crash.png")
    fig_stress = _b64_img(FIG_DIR / "fig6_stress_plateau_heatmap.png")
    fig_onnx = _b64_img(FIG_DIR / "fig7_onnx_pareto_frontier.png")
    fig_parity = _b64_img(FIG_DIR / "fig8_onnx_parity_scatter.png")
    fig_candle = _b64_img(ROOT / "charts" / "w30_plain" / "2026-11-25.png")
    fig_attn = _b64_img(ROOT / "results" / "vit_attention_samples" / "bullish_ce_2026-08-04.png")

    # Build Cross-Index rows directly from results/cross_index_summary.csv
    cross_rows = []
    for _, r in d["cross"].iterrows():
        hl = " class='hl-row'" if any(k in str(r["Metric"]) for k in ["Trend Fusion Accuracy", "Trend Fusion ROC-AUC", "Total Return", "Sharpe", "Max Drawdown", "Model Size", "CPU Speedup"]) else ""
        cross_rows.append(
            f"<tr{hl}><td>{_esc(r['Category'])}</td><td>{_esc(r['Metric'])}</td>"
            f"<td class='num'>{_esc(r['NIFTY 50'])}</td><td class='num'>{_esc(r['BANKNIFTY'])}</td></tr>"
        )
    cross_html = "\n".join(cross_rows)

    # Build Modality Ablation rows from results/modality_ablation_v3.csv
    abl_rows = []
    for _, r in d["ablation"].iterrows():
        hl = " class='hl-row'" if "late_fusion_v4" in str(r["model"]) else ""
        abl_rows.append(
            f"<tr{hl}><td><code>{_esc(r['model'])}</code></td><td>{_esc(r['modality_description'])}</td>"
            f"<td class='num'>{r['accuracy']*100:.2f}%</td><td class='num'>{r['f1']:.4f}</td>"
            f"<td class='num'>{r['mcc']:+.4f}</td><td class='num'>{r['roc_auc']:.4f}</td>"
            f"<td class='num'>{r['brier_score']:.4f}</td><td class='num'>{r['ece']:.4f}</td></tr>"
        )
    abl_html = "\n".join(abl_rows)

    # Build Stat Tests rows from results/statistical_tests.csv
    stat_rows = []
    for _, r in d["stat_tests"].iterrows():
        sig = str(r["significance_badge"])
        hl = " class='hl-row'" if "*" in sig else ""
        stat_rows.append(
            f"<tr{hl}><td>{_esc(r['test_name'])}</td><td><code>{_esc(r['comparison'])}</code></td>"
            f"<td>{_esc(r['metric'])}</td><td class='num'>{r['diff_value']:+.4f}</td>"
            f"<td class='num'>[{r['ci_95_low']:+.3f}, {r['ci_95_high']:+.3f}]</td>"
            f"<td class='num'>{_fmt_p(float(r['p_value']))}</td><td><b>{_esc(sig)}</b></td></tr>"
        )
    stat_html = "\n".join(stat_rows)

    # Build Backtest Summary rows from results/backtest_summary.csv (v4 + key baselines)
    keep_strats = [
        ("real_nse_option_spread_volscaled_v4", 15),
        ("real_nse_option_spread_v4", 15),
        ("option_edge_trend_shield_v4", 5),
        ("option_edge_long_short_v4", 5),
        ("nifty_buy_and_hold", 5),
        ("option_edge_late_fusion_v4", 5),
        ("prev_direction_baseline", 5),
    ]
    bt_df = d["bt_sum"].copy()
    bt_rows = []
    for s_name, c_bps in keep_strats:
        sub = bt_df[(bt_df["strategy"] == s_name) & (bt_df["cost_bps"].round().astype(int) == c_bps)]
        if sub.empty:
            sub = bt_df[bt_df["strategy"] == s_name]
        if sub.empty:
            continue
        r = sub.iloc[0]
        hl = " class='hl-row'" if s_name == "real_nse_option_spread_volscaled_v4" else ""
        cost_col = f"{int(round(r['cost_bps']))} bps"
        bt_rows.append(
            f"<tr{hl}><td><code>{_esc(r['strategy'])}</code></td><td class='num'>{cost_col}</td>"
            f"<td class='num'>{r['total_return_pct']:+.2f}%</td><td class='num'>{r['annualized_return_pct']:+.2f}%</td>"
            f"<td class='num'>{r['sharpe_ratio']:.3f}</td><td class='num'>{r['sortino_ratio']:.3f}</td>"
            f"<td class='num'>{r['max_drawdown_pct']:.2f}%</td><td class='num'>{r['calmar_ratio']:.3f}</td>"
            f"<td class='num'>{int(r['n_trades'])}</td></tr>"
        )
    bt_html = "\n".join(bt_rows)

    # Build NIFTY 15-cell stress grid table from results/stress_test_grid.csv
    st_nf = d["stress"][d["stress"]["index"] == "NIFTY 50"].copy()
    stress_rows = []
    for sl in sorted(st_nf["base_sleeve"].unique()):
        sub = st_nf[st_nf["base_sleeve"] == sl].set_index("slippage_bps")
        hl = " class='hl-row'" if abs(sl - 0.06) < 1e-6 else ""
        c15 = sub.loc[15.0]
        c25 = sub.loc[25.0]
        c35 = sub.loc[35.0]
        stress_rows.append(
            f"<tr{hl}><td><b>{int(round(sl*100))}%</b></td>"
            f"<td class='num'>{c15['total_return_pct']:+.2f}% / {c15['sharpe_ratio']:.2f} / {c15['calmar_ratio']:.2f}</td>"
            f"<td class='num'>{c25['total_return_pct']:+.2f}% / {c25['sharpe_ratio']:.2f} / {c25['calmar_ratio']:.2f}</td>"
            f"<td class='num'>{c35['total_return_pct']:+.2f}% / {c35['sharpe_ratio']:.2f} / {c35['calmar_ratio']:.2f}</td>"
            f"<td class='num'>{c15['max_drawdown_pct']:.2f}%</td></tr>"
        )
    stress_html = "\n".join(stress_rows)

    # Build Crash Audit rows (NIFTY 50 + BANKNIFTY key shock windows)
    cr_df = d["crash"][d["crash"]["window"].str.contains("Election|FII", case=False, na=False)].copy()
    crash_rows = []
    for _, r in cr_df.iterrows():
        hl = " class='hl-row'" if "volscaled" in str(r["strategy"]) else ""
        crash_rows.append(
            f"<tr{hl}><td>{_esc(r['index'])}</td><td>{_esc(r['window'])}</td>"
            f"<td><code>{_esc(r['strategy'])}</code></td>"
            f"<td class='num'>{r['window_return_pct']:+.2f}%</td>"
            f"<td class='num'>{r['window_max_dd_pct']:.2f}%</td>"
            f"<td class='num'>{r['window_ann_vol_pct']:.2f}%</td></tr>"
        )
    crash_html = "\n".join(crash_rows)

    # Build ONNX Benchmark rows (NIFTY 50 all 6 + BANKNIFTY CPU FP32 & INT8)
    onnx_rows = []
    for _, r in d["onnx_nf"].iterrows():
        hl = " class='hl-row'" if r["variant"] == "onnx_int8" else ""
        onnx_rows.append(
            f"<tr{hl}><td><code>{_esc(r['variant'])}</code></td><td>NIFTY 50</td><td>{_esc(r['precision'])}</td>"
            f"<td class='num'>{r['model_size_mb']:.2f} MiB</td><td class='num'>{r['size_reduction_x']:.2f}×</td>"
            f"<td class='num'>{r['b1_mean_ms']:.2f} ms</td><td class='num'>{r['b1_p95_ms']:.2f} ms</td>"
            f"<td class='num'>{r['speedup_vs_pt_cpu']:.2f}×</td>"
            f"<td class='num'>{r['fold5_accuracy']*100:.2f}% / {r['fold5_f1']:.4f}</td></tr>"
        )
    for v_pick in ["pytorch_fp32_cpu", "onnx_int8"]:
        sub_b = d["onnx_bn"][d["onnx_bn"]["variant"] == v_pick]
        if len(sub_b):
            r = sub_b.iloc[0]
            hl = " class='hl-row'" if v_pick == "onnx_int8" else ""
            onnx_rows.append(
                f"<tr{hl}><td><code>bn_{_esc(r['variant'])}</code></td><td>BANKNIFTY</td><td>{_esc(r['precision'])}</td>"
                f"<td class='num'>{r['model_size_mb']:.2f} MiB</td><td class='num'>{r['size_reduction_x']:.2f}×</td>"
                f"<td class='num'>{r['b1_mean_ms']:.2f} ms</td><td class='num'>{r['b1_p95_ms']:.2f} ms</td>"
                f"<td class='num'>{r['speedup_vs_pt_cpu']:.2f}×</td>"
                f"<td class='num'>{r['fold5_accuracy']*100:.2f}% / {r['fold5_f1']:.4f}</td></tr>"
            )
    onnx_html = "\n".join(onnx_rows)

    # Team table rows
    team_rows = "\n".join(
        f"<tr><td style='text-align:center;width:16%;'>{sr}</td><td><b>{_esc(name)}</b></td></tr>"
        for sr, name in META["team"]
    )
    team_inline = ", ".join(name for _, name in META["team"])

    # Proof placeholder/image blocks
    ph_meeting1 = _proof_box(
        "meeting1.png",
        "Initial Scoping Meeting Screenshot (26-08-2026)",
        "Figure 3.1",
        "Initial project scoping call with Company Mentor Manav Sutar (SingleCore Labs) on 26-08-2026 locking data sources, Black-76 local math, and zero-leakage validation rules.",
    )
    ph_proposal_email = _proof_box(
        "proposal_email.png",
        "Scoping & Requirements Email Proof (26-08-2026)",
        "Figure 3.2",
        "Email correspondence confirming sponsored project scope, deliverable checklist, and strict purged walk-forward constraints.",
    )
    ph_meeting2 = _proof_box(
        "meeting2.png",
        "Mid-Term Technical Review Screenshot (15-10-2026)",
        "Figure 3.3",
        "Mid-term technical review session approving the pivot to v4 Simplex Late Fusion, 15–35 DTE vertical debit spreads with VIX throttling, and dual TreeSHAP + ViT explainability.",
    )
    ph_sponsorship = _proof_box(
        "sponsorship_letter.png",
        "Sponsorship Letter (PDF)",
        "Figure 5.1",
        "Official industry sponsorship confirmation letter issued by SingleCore Labs for Group TY_G_01.",
        tall=True,
    )
    ph_cal_invite = _proof_box(
        "calendar_invite.png",
        "Final Walkthrough Google Meet Calendar Invite (04-12-2026, 5:00 PM IST)",
        "Figure 9.1",
        "Scheduled final demo walkthrough invitation sent to Manav Sutar (SingleCore Labs) for 04-12-2026, 5:00 PM – 5:30 PM IST.",
    )
    ph_final_email = _proof_box(
        "final_email.png",
        "Final Asynchronous Submission Email Screenshot (04-12-2026, 5:42 PM IST)",
        "Figure 9.2",
        "Asynchronous submission email sent at 5:42 PM IST containing repository link, Google Drive demo video, 15/15 verification output, and dashboard screenshots.",
    )
    ph_completion = _proof_box(
        "completion_letter.png",
        "Completion Letter (PDF)",
        "Figure 10.1",
        "Official sponsored project completion certificate issued by SingleCore Labs upon review of OptionEdge deliverables.",
        tall=True,
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>OptionEdge — Sponsored Project Proof of Work</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 20mm 18mm 18mm 18mm;
    @top-left {{
      content: "OptionEdge | Sponsored Project Proof of Work";
      font-family: "Segoe UI", Inter, Helvetica, Arial, sans-serif;
      font-size: 8.0pt;
      color: #4B5563;
      border-bottom: 0.75pt solid #D1D5DB;
      padding-bottom: 4pt;
      margin-bottom: 5pt;
      white-space: nowrap;
    }}
    @top-center {{
      content: "";
      border-bottom: 0.75pt solid #D1D5DB;
      padding-bottom: 4pt;
      margin-bottom: 5pt;
    }}
    @top-right {{
      content: "Group {META['group_no']}";
      font-family: "Segoe UI", Inter, Helvetica, Arial, sans-serif;
      font-size: 8.0pt;
      font-weight: 600;
      color: #14284B;
      border-bottom: 0.75pt solid #D1D5DB;
      padding-bottom: 4pt;
      margin-bottom: 5pt;
      white-space: nowrap;
    }}
    @bottom-right {{
      content: "Page " counter(page);
      font-family: "Segoe UI", Inter, Helvetica, Arial, sans-serif;
      font-size: 8.0pt;
      color: #4B5563;
      white-space: nowrap;
    }}
    @bottom-left {{
      content: "VIT Pune · Dept. of AI & DS · {META['academic_year']}";
      font-family: "Segoe UI", Inter, Helvetica, Arial, sans-serif;
      font-size: 7.8pt;
      color: #6B7280;
      white-space: nowrap;
    }}
  }}
  @page :first {{
    margin: 18mm 18mm 18mm 18mm;
    @top-left {{ content: none; border: none; }}
    @top-center {{ content: none; border: none; }}
    @top-right {{ content: none; border: none; }}
    @bottom-left {{ content: none; }}
    @bottom-right {{ content: none; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", Inter, Helvetica, Arial, sans-serif;
    font-size: 9.2pt;
    line-height: 1.42;
    color: #1F2937;
    margin: 0;
    padding: 0;
  }}

  /* Cover Page */
  .cover-page {{
    min-height: 256mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    page-break-after: always;
  }}
  .cover-inst {{
    text-align: center;
    border-bottom: 2.5pt solid #14284B;
    padding-bottom: 12pt;
    margin-bottom: 18pt;
  }}
  .cover-inst .inst-name {{
    font-size: 16pt;
    font-weight: 700;
    color: #14284B;
    letter-spacing: 0.3px;
  }}
  .cover-inst .dept-name {{
    font-size: 11.5pt;
    font-weight: 600;
    color: #2563EB;
    margin-top: 3pt;
  }}
  .cover-inst .ay-name {{
    font-size: 9.5pt;
    color: #4B5563;
    margin-top: 3pt;
  }}
  .cover-banner {{
    background: #14284B;
    color: #FFFFFF;
    text-align: center;
    padding: 16pt 18pt;
    border-radius: 6pt;
    margin-bottom: 18pt;
    border-left: 6pt solid #2563EB;
  }}
  .cover-banner .b-kicker {{
    font-size: 10pt;
    letter-spacing: 2.2px;
    text-transform: uppercase;
    color: #93C5FD;
    font-weight: 700;
  }}
  .cover-banner .b-main {{
    font-size: 17pt;
    font-weight: 700;
    margin-top: 4pt;
    color: #FFFFFF;
  }}
  .cover-hero {{
    text-align: center;
    padding: 10pt 12pt 16pt 12pt;
    margin-bottom: 12pt;
  }}
  .cover-hero .proj-title {{
    font-size: 32pt;
    font-weight: 800;
    color: #14284B;
    letter-spacing: -0.5px;
    margin: 0;
  }}
  .cover-hero .proj-sub {{
    font-size: 12pt;
    color: #374151;
    margin-top: 8pt;
    font-weight: 500;
  }}
  .cover-section-lbl {{
    font-size: 10pt;
    font-weight: 700;
    color: #14284B;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    margin: 12pt 0 5pt 0;
  }}
  .cover-footer {{
    text-align: center;
    font-size: 8.5pt;
    color: #6B7280;
    border-top: 1pt solid #D1D5DB;
    padding-top: 8pt;
    margin-top: 14pt;
  }}

  /* Headings */
  h1 {{
    font-size: 15pt;
    font-weight: 700;
    color: #14284B;
    border-bottom: 1.8pt solid #14284B;
    padding-bottom: 4pt;
    margin: 0 0 10pt 0;
    page-break-after: avoid;
  }}
  h1 .sec-idx {{
    color: #2563EB;
    margin-right: 5pt;
  }}
  h2 {{
    font-size: 11.4pt;
    font-weight: 700;
    color: #14284B;
    margin: 13pt 0 5pt 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10pt;
    font-weight: 700;
    color: #2563EB;
    margin: 9pt 0 4pt 0;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 7pt 0; text-align: justify; }}
  ul, ol {{ margin: 4pt 0 9pt 0; padding-left: 17pt; }}
  li {{ margin-bottom: 3.5pt; text-align: justify; }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.4pt;
    background: #F4F7FB;
    border: 0.5pt solid #D1D5DB;
    border-radius: 3pt;
    padding: 0.5pt 3pt;
    color: #14284B;
  }}
  a {{ color: #2563EB; text-decoration: none; word-break: break-all; }}
  .page-break {{ page-break-before: always; }}

  /* Tables */
  table.doc-tbl {{
    width: 100%;
    border-collapse: collapse;
    margin: 5pt 0 9pt 0;
    font-size: 8.2pt;
    line-height: 1.30;
    break-inside: avoid;
  }}
  table.doc-tbl.allow-break {{ break-inside: auto; }}
  table.doc-tbl.allow-break tr {{ break-inside: avoid; }}
  table.doc-tbl.compact {{ font-size: 7.6pt; line-height: 1.26; }}
  table.doc-tbl thead th {{
    background: #14284B;
    color: #FFFFFF;
    font-weight: 600;
    text-align: left;
    padding: 4.5pt 5.5pt;
    border: 0.6pt solid #14284B;
  }}
  table.doc-tbl td {{
    padding: 3.8pt 5.5pt;
    border: 0.6pt solid #D1D5DB;
    vertical-align: top;
  }}
  table.doc-tbl tbody tr:nth-child(even) {{ background: #F4F7FB; }}
  table.doc-tbl tbody tr.hl-row {{ background: #EFF6FF !important; font-weight: 600; }}
  table.doc-tbl th.num, table.doc-tbl td.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}
  .status-pill {{
    display: inline-block;
    background: #DCFCE7;
    color: #166534;
    border: 0.6pt solid #86EFAC;
    border-radius: 10pt;
    padding: 1pt 7pt;
    font-size: 7.6pt;
    font-weight: 700;
    white-space: nowrap;
  }}

  /* Callout Boxes */
  .callout {{
    background: #F4F7FB;
    border: 0.8pt solid #D1D5DB;
    border-left: 3.5pt solid #2563EB;
    border-radius: 4pt;
    padding: 9pt 11pt;
    margin: 8pt 0 11pt 0;
    break-inside: avoid;
  }}
  .callout.navy {{ border-left-color: #14284B; }}
  .callout.green {{ background: #F0FDF4; border-left-color: #15803D; border-color: #BBF7D0; }}
  .callout-title {{
    font-weight: 700;
    color: #14284B;
    font-size: 9.4pt;
    margin-bottom: 4pt;
  }}

  /* KPI Strip */
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8pt;
    margin: 8pt 0 11pt 0;
    break-inside: avoid;
  }}
  .kpi-card {{
    background: #F4F7FB;
    border: 0.75pt solid #D1D5DB;
    border-top: 2.5pt solid #2563EB;
    border-radius: 4pt;
    padding: 7pt 8pt;
  }}
  .kpi-card.navy {{ border-top-color: #14284B; }}
  .kpi-lbl {{ font-size: 7.3pt; font-weight: 700; text-transform: uppercase; color: #4B5563; }}
  .kpi-val {{ font-size: 14pt; font-weight: 800; color: #14284B; margin: 2pt 0; }}
  .kpi-sub {{ font-size: 7.2pt; color: #4B5563; line-height: 1.25; }}

  /* Figures & Placeholders */
  .fig-box {{
    margin: 6pt 0 9pt 0;
    text-align: center;
    break-inside: avoid;
  }}
  .fig-box img {{
    max-width: 100%;
    max-height: 106mm;
    width: auto;
    height: auto;
    border: 0.75pt solid #D1D5DB;
    border-radius: 4pt;
    padding: 3.5pt;
    background: #FFFFFF;
  }}
  .fig-box.tall-fig img {{
    max-height: 120mm;
  }}
  .fig-box.full-letter img {{
    max-height: 222mm;
  }}
  .fig-cap {{
    font-size: 8.0pt;
    color: #4B5563;
    margin-top: 3pt;
    text-align: left;
    line-height: 1.32;
  }}
  .placeholder-box {{
    border: 1.5pt dashed #9CA3AF;
    background: #F9FAFB;
    border-radius: 6pt;
    min-height: 54mm;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 12pt;
    text-align: center;
  }}
  .placeholder-box.tall-placeholder {{
    min-height: 215mm;
  }}
  .ph-title {{
    font-size: 10.2pt;
    font-weight: 600;
    color: #4B5563;
  }}
  .ph-sub {{
    font-size: 8pt;
    color: #6B7280;
    margin-top: 5pt;
  }}
  .pair-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10pt;
    margin: 6pt 0 10pt 0;
    break-inside: avoid;
  }}
  .pair-grid img {{
    width: 100%;
    max-height: 68mm;
    object-fit: contain;
    border: 0.75pt solid #D1D5DB;
    border-radius: 4pt;
    background: #0F172A;
    padding: 3pt;
  }}
  .meta-box {{
    background: #F4F7FB;
    border: 0.75pt solid #D1D5DB;
    border-radius: 4pt;
    padding: 7pt 10pt;
    margin-bottom: 8pt;
    font-size: 8.8pt;
    break-inside: avoid;
  }}
</style>
</head>
<body>

<!-- ======================== COVER PAGE (PAGE 1) ======================== -->
<div class="cover-page">
  <div>
    <div class="cover-inst">
      <div class="inst-name">{_esc(META['institution'])}</div>
      <div class="dept-name">{_esc(META['department'])}</div>
      <div class="ay-name">Academic Year {_esc(META['academic_year'])}</div>
    </div>

    <div class="cover-banner">
      <div class="b-kicker">SPONSORED PROJECT</div>
      <div class="b-main">Proof of Work Document</div>
    </div>

    <div class="cover-hero">
      <h1 class="proj-title" style="border:none;padding:0;text-align:center;">{_esc(META['project_title'])}</h1>
      <div class="proj-sub">{_esc(META['subtitle'])}</div>
    </div>

    <div class="cover-section-lbl">Project &amp; Sponsorship Metadata</div>
    <table class="doc-tbl">
      <tbody>
        <tr><td style="width:32%;font-weight:700;color:#14284B;">Group Number</td><td><b>{_esc(META['group_no'])}</b></td></tr>
        <tr><td style="font-weight:700;color:#14284B;">Project Guide</td><td>{_esc(META['guide'])}</td></tr>
        <tr><td style="font-weight:700;color:#14284B;">Sponsoring Company</td><td><b>{_esc(META['company'])}</b></td></tr>
        <tr><td style="font-weight:700;color:#14284B;">Company Mentor</td><td>{_esc(META['mentor_name'])} (<code>{_esc(META['mentor_email'])}</code>)</td></tr>
        <tr><td style="font-weight:700;color:#14284B;">Domain</td><td>{_esc(META['domain'])}</td></tr>
      </tbody>
    </table>

    <div class="cover-section-lbl">Team Members</div>
    <table class="doc-tbl">
      <thead>
        <tr><th style="text-align:center;width:16%;">Sr. No.</th><th>Name of Student</th></tr>
      </thead>
      <tbody>
        {team_rows}
      </tbody>
    </table>
  </div>

  <div class="cover-footer">
    Submitted in partial fulfillment of Sponsored Project evaluation · {_esc(META['department'])} · {_esc(META['institution'])} · {_esc(META['academic_year'])}
  </div>
</div>

<!-- ======================== TOC + SECTION 1 (PAGE 2) ======================== -->
<h1>Table of Contents</h1>
<table class="doc-tbl compact">
  <thead>
    <tr><th style="width:12%;">Section</th><th>Document Section Title</th><th style="width:34%;">Key Contents</th></tr>
  </thead>
  <tbody>
    <tr><td><b>Section 1</b></td><td>Project Information</td><td>Metadata, mentorship, stack, repository &amp; demo links</td></tr>
    <tr><td><b>Section 2</b></td><td>Project Overview and Objectives</td><td>4 market/ML research gaps, OptionEdge summary &amp; 8 objectives</td></tr>
    <tr><td><b>Section 3</b></td><td>Interaction with the Sponsor Company</td><td>Meeting timeline, scoping notes, mid-term Q&amp;A pivot &amp; pre-final check</td></tr>
    <tr><td><b>Section 4</b></td><td>Information Shared by the Company</td><td>Consolidated requirements matrix &amp; specification summary</td></tr>
    <tr><td><b>Section 5</b></td><td>Sponsorship Letter</td><td>Official industry sponsorship confirmation (SingleCore Labs)</td></tr>
    <tr><td><b>Section 6</b></td><td>Our Work: Approach, Architecture &amp; Implementation</td><td>8-stage plan, 15-row compliance, architecture flowchart, Black-76 &amp; WF</td></tr>
    <tr><td><b>Section 7</b></td><td>Results and Evaluation</td><td>Cross-index metrics, ablations, stat tests, real NSE backtest &amp; ONNX INT8</td></tr>
    <tr><td><b>Section 8</b></td><td>Final Deliverables, Repository and Demo</td><td>Artifact links, deliverables checklist &amp; executive conclusion</td></tr>
    <tr><td><b>Section 9</b></td><td>Final Submission to the Company</td><td>04-12-2026 walkthrough invite, email proof &amp; asynchronous sign-off</td></tr>
    <tr><td><b>Section 10</b></td><td>Completion Letter</td><td>Official industry completion certificate placeholder</td></tr>
  </tbody>
</table>

<h1 style="margin-top:16pt;"><span class="sec-idx">1.</span>Project Information</h1>
<table class="doc-tbl">
  <thead>
    <tr><th style="width:28%;">Attribute</th><th>Verified Project Detail</th></tr>
  </thead>
  <tbody>
    <tr><td><b>Project Title</b></td><td><b>{_esc(META['project_title'])}</b> — {_esc(META['subtitle'])}</td></tr>
    <tr><td><b>Project Type</b></td><td>Industry-Sponsored Project, technically mentored and reviewed by the sponsoring company</td></tr>
    <tr><td><b>Group Number</b></td><td>{_esc(META['group_no'])}</td></tr>
    <tr><td><b>Faculty Guide</b></td><td>{_esc(META['guide'])}, {_esc(META['department'])}, {_esc(META['institution'])}</td></tr>
    <tr><td><b>Sponsoring Company</b></td><td>{_esc(META['company'])}</td></tr>
    <tr><td><b>Company Mentor</b></td><td>{_esc(META['mentor_name'])} (<code>{_esc(META['mentor_email'])}</code>)</td></tr>
    <tr><td><b>Team Size (5 Members)</b></td><td>{_esc(team_inline)}</td></tr>
    <tr><td><b>Technology Stack</b></td><td>Python 3.14, PyTorch (CUDA/CPU), <code>timm</code> Vision Transformer (<code>vit_tiny_patch16_224</code>), scikit-image HOG, XGBoost, LightGBM / scikit-learn, Native Exact TreeSHAP, Local Black-76 Put-Call Parity &amp; 64-Step Bisection Solver, ONNX Runtime Dynamic INT8, Streamlit 1.68, Plotly, SQLite, <code>yfinance</code>, <code>pytest</code></td></tr>
    <tr><td><b>Source Code (GitHub)</b></td><td><code>{_esc(META['github_url'])}</code></td></tr>
    <tr><td><b>Final Demo Link</b></td><td><a href="{_esc(META['demo_url'])}">{_esc(META['demo_url'])}</a></td></tr>
  </tbody>
</table>

<!-- ======================== SECTION 2 (PAGE 3) ======================== -->
<div class="page-break"></div>
<h1><span class="sec-idx">2.</span>Project Overview and Objectives</h1>

<h2>2.1 Background and Problem Statement</h2>
<p>India's National Stock Exchange (NSE) operates the largest equity index derivatives marketplace globally by contract volume, anchored by the <b>NIFTY 50</b> and <b>BANKNIFTY</b> option chains. Unlike raw cash-market OHLC price bars, liquid options contracts continuously aggregate forward-looking institutional expectations regarding implied volatility skew, tail-risk hedging demand, dealer gamma exposure, and open-interest positioning. Despite this information richness, existing academic and retail machine-learning pipelines for Indian equities exhibit four structural deficiencies that prevent real-world quantitative deployment:</p>

<ol>
  <li><b>Single-Modality Tunnel Vision:</b> Conventional pipelines rely either purely on lagged numerical indicators (ignoring visual multi-bar candlestick geometry) or purely on image-converted charts (remaining completely blind to options implied volatility surfaces, dealer gamma, and macroeconomic cross-asset spillovers).</li>
  <li><b>Data Leakage from Overlapping Windows and Unlagged Macro Feeds:</b> Numerous published Vision Transformer (ViT) candlestick papers randomly shuffle sliding 30-day chart images across training and testing splits, leaking 29 of 30 identical price bars across splits and inflating accuracy to mirage levels (90%+). Simultaneously, aligning same-day U.S. closing indices onto NSE trading dates introduces overnight look-ahead bias because U.S. exchanges settle hours after NSE closes at 15:30 IST.</li>
  <li><b>Black-Box Predictions Without Auditability:</b> Unexplained neural probabilities cannot pass institutional risk-committee review. Quant analysts require both local visual attribution (confirming which candles drove the vision branch) and mathematically exact tabular feature attribution (confirming whether options microstructure or macro cues drove each daily signal).</li>
  <li><b>Unrealistic Paper Backtests &amp; Heavy GPU Deployment:</b> Evaluating classifiers on frictionless daily spot-index flipping ignores option theta decay, realistic bid-ask slippage, market crash drawdowns, and capital constraints. Moreover, full-precision FP32 Vision Transformers require discrete GPU infrastructure, complicating lightweight CPU deployment.</li>
</ol>

<h2>2.2 Overview of OptionEdge</h2>
<p><b>OptionEdge</b> is an industry-sponsored, zero-leakage multi-modal AI research terminal designed specifically for Indian index options (<b>NIFTY 50</b> and <b>BANKNIFTY</b>). The platform ingests five years of official local NSE F&amp;O bhavcopy files (2021–2026), computes model-free implied forward prices via Black-76 put-call parity and 64-step bisection implied volatility without paid market-data APIs, renders strictly backward-looking 30-bar candlestick charts, and fuses four specialized modality branches through <b>v4 Simplex Late Fusion</b> across five expanding purged walk-forward folds (<b>700 strictly unseen out-of-sample trading sessions: 2024-01-16 to 2026-11-25</b>).</p>

<p>Rather than limiting evaluation to noisy 1-day direction, OptionEdge predicts across three aligned horizons—<b>Task A (1-Day Direction)</b>, <b>Task B (Weekly Options Trend Regime)</b>, and <b>Task C (5-Day Significant Swings)</b>—and routes causal signals into actual historical <b>15–35 DTE NSE vertical debit spreads</b> protected by a strictly causal India VIX volatility-targeting sleeve and a high-water-mark (HWM) drawdown throttle. Every neural prediction is compressed into a <b>6.11 MiB ONNX Dynamic INT8 CPU model</b> (~7–12.5 ms latency, zero GPU dependency), explained via dual <b>ViT CLS Attention + Exact Native TreeSHAP</b>, audited by <b>15 automated pytest causality suites</b>, and served inside an interactive 5-tab dual-index Streamlit research terminal with live Yahoo Finance session scoring.</p>

<div class="kpi-row">
  <div class="kpi-card navy">
    <div class="kpi-lbl">Weekly Trend (NIFTY)</div>
    <div class="kpi-val">95.14%</div>
    <div class="kpi-sub">0.9821 AUC · McNemar p=0.0043 **</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-lbl">Vol-Scaled NSE Spreads</div>
    <div class="kpi-val">+55.83%</div>
    <div class="kpi-sub">Sharpe 0.87 · Calmar 1.13 · DD -15.26%</div>
  </div>
  <div class="kpi-card navy">
    <div class="kpi-lbl">ONNX INT8 Edge Model</div>
    <div class="kpi-val">6.11 MiB</div>
    <div class="kpi-sub">3.47× Smaller · 2.43–2.52× CPU Speed</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-lbl">Zero-Leakage Audit</div>
    <div class="kpi-val">15 / 15</div>
    <div class="kpi-sub">All Causality, Parity &amp; SHAP Passed</div>
  </div>
</div>

<h2>2.3 Project Objectives</h2>
<ul>
  <li><b>Local Black-76 Options Pricing Engine:</b> Build a completely self-contained put-call parity forward solver and 64-step bisection IV/Greeks calculator across 5 years of official NSE F&amp;O bhavcopy chains for both NIFTY 50 and BANKNIFTY, filtering out synthetic settlement quotes.</li>
  <li><b>Strict Zero-Leakage Feature &amp; Validation Architecture:</b> Enforce strict <code>shift(1)</code> lagging on all six non-Indian global macro feeds, chronological 5-fold expanding purged walk-forward splits (1-day/5-day purge gaps, 700 OOF days), and fold-isolated scalers/PCA/calibration.</li>
  <li><b>Four-Modality Specialist Late Fusion:</b> Integrate visual candlestick representations (frozen <code>vit_tiny_patch16_224</code> + Dalal-Triggs HOG), Black-76 options microstructure, price technicals, and lagged global macro via inner-validation L2-regularized simplex stacking (<code>v4</code>).</li>
  <li><b>Multi-Task Forecasting &amp; Formal Statistical Rigor:</b> Evaluate 1-day direction, weekly trend regime, and 5-day significant breakouts against persistence and single-modality baselines using Exact McNemar, Newey-West Diebold-Mariano, and 5,000-resample Circular Block-Bootstrap tests.</li>
  <li><b>Institutional Real-NSE Vertical Spread Backtesting:</b> Simulate capped-loss 15–35 DTE Bull Call and Bear Put vertical debit spreads on actual historical NSE chain prices with 15 bps/side slippage, 6.5% RBI T-Bill collateral yield, causal VIX sizing, HWM drawdown throttling, named Indian crash audits, and a 30-point stress grid.</li>
  <li><b>Frozen-Hyperparameter Cross-Index Validation:</b> Transfer 100% frozen NIFTY 50 architectures, split dates, and risk thresholds onto BANKNIFTY without retuning to establish honest out-of-sample generalization.</li>
  <li><b>Dual Explainability &amp; ONNX INT8 Edge Optimization:</b> Deliver on-demand ViT CLS self-attention overlays alongside mathematically exact TreeSHAP attributions (additivity error &lt; 10<sup>-4</sup>), and quantize the end-to-end neural model to ONNX Dynamic INT8 for sub-15 ms GPU-free CPU inference.</li>
  <li><b>Interactive Dual-Index Quant Terminal &amp; Automated Audit:</b> Package all workflows into a 5-tab Streamlit terminal featuring a <code>NIFTY 50 | BANKNIFTY</code> switcher, live <code>yfinance</code> session mode, 5-slider What-If simulator, clickable spread payoff diagrams, and one-command <code>verify_all.py</code> verification.</li>
</ul>

<!-- ======================== SECTION 3 (PAGES 4-6) ======================== -->
<div class="page-break"></div>
<h1><span class="sec-idx">3.</span>Interaction with the Sponsor Company (Meetings &amp; Emails)</h1>

<p>Throughout the 2026–27 academic cycle, Group <b>{_esc(META['group_no'])}</b> maintained structured technical checkpoints with Company Mentor <b>{_esc(META['mentor_name'])}</b> at <b>{_esc(META['company'])}</b> to align modeling design, risk engineering, verification standards, and deployment deliverables with industry expectations.</p>

<h2>3.1 Timeline of Interaction</h2>
<table class="doc-tbl">
  <thead>
    <tr><th style="width:18%;">Date</th><th style="width:28%;">Event / Mode</th><th>Key Technical Outcome</th></tr>
  </thead>
  <tbody>
    <tr>
      <td><b>26-08-2026</b></td>
      <td>Initial Project Scoping Call &amp; Requirements Email</td>
      <td>Locked 5-year local NSE F&amp;O bhavcopy ingestion, local Black-76 put-call parity Greeks (zero paid APIs), strict purged walk-forward validation, and <code>t-1</code> global macro lagging.</td>
    </tr>
    <tr>
      <td><b>15-10-2026</b></td>
      <td>Mid-Term Technical Review &amp; Architecture Pivot</td>
      <td>Approved pivoting from early-concatenation (<code>v3</code>) to 4-modality specialist Simplex Late Fusion (<code>v4</code>), replacing naked weekly option buying with 15–35 DTE vertical debit spreads + causal VIX/HWM throttle, and integrating dual ViT + TreeSHAP explainability.</td>
    </tr>
    <tr>
      <td><b>26-11-2026 /<br>27-11-2026</b></td>
      <td>Pre-Final Results &amp; Deployment Verification Check</td>
      <td>Mentor reviewed NIFTY 50 OOF performance (<code>95.14%</code> trend, <code>+55.83%</code> spreads) and requested (1) zero-retuning BANKNIFTY cross-index validation and (2) ONNX INT8 CPU edge optimization + automated zero-leakage test suite.</td>
    </tr>
    <tr>
      <td><b>04-12-2026<br>(5:00–5:42 PM)</b></td>
      <td>Final Demo Walkthrough Invite &amp; Async Submission Email</td>
      <td>Final walkthrough Google Meet scheduled (5:00–5:30 PM IST); mentor was unavailable due to a scheduling conflict, so the team submitted the full verification package, demo video, repository link, and screenshots via email at 5:42 PM IST for asynchronous sign-off.</td>
    </tr>
  </tbody>
</table>

<h2>3.2 First Scoping Interaction (26-08-2026)</h2>
<div class="meta-box">
  <b>Date:</b> 26-08-2026 &nbsp;|&nbsp; <b>Participants:</b> Manav Sutar (SingleCore Labs) &amp; Group TY_G_01 (All 5 Members) &nbsp;|&nbsp; <b>Mode:</b> Online Scoping Call + Follow-up Email
</div>
<p><b>Discussion Points:</b> The team presented the initial vision of combining visual candlestick patterns with Indian index options microstructure. The mentor emphasized that academic finance models routinely fail production vetting due to three mistakes: relying on third-party paid Greeks APIs that break reproducibility, allowing look-ahead leakage via random train-test splits or same-day U.S. closing prices, and omitting realistic transaction friction.</p>
<p><b>Locked Decisions &amp; Outcomes:</b></p>
<ul>
  <li>All options analytics must derive from local historical NSE F&amp;O bhavcopy files using an auditable Black-76 put-call parity forward and bisection IV solver.</li>
  <li>All non-Indian global macro features (<code>^GSPC</code>, <code>^IXIC</code>, <code>^VIX</code>, <code>INR=X</code>, <code>BZ=F</code>, <code>^TNX</code>) must be lagged strictly by one trading session (<code>shift(1)</code>).</li>
  <li>Every experiment must run on a fixed chronological expanding purged walk-forward schedule with zero test-set peeking.</li>
</ul>

{ph_meeting1}
{ph_proposal_email}

<div class="page-break"></div>
<h2>3.3 Mid-Term Architecture Review (15-10-2026)</h2>
<div class="meta-box">
  <b>Date:</b> 15-10-2026 &nbsp;|&nbsp; <b>Participants:</b> Manav Sutar (SingleCore Labs), Dr. Gopal Upadhye (Review Update) &amp; Group TY_G_01 &nbsp;|&nbsp; <b>Focus:</b> Fusion Bottleneck, Execution Realism &amp; Explainability
</div>
<p>During the mid-term audit, the team shared v3 ablation diagnostics showing that early concatenation of 43 heterogeneous features diluted 1-day signal (ROC-AUC <code>0.4995</code>, ECE <code>0.0857</code>) and that naive short-DTE naked option buying suffered severe theta decay and crash drawdowns. Three pivotal architectural decisions were finalized with the mentor:</p>

<table class="doc-tbl">
  <thead>
    <tr><th style="width:28%;">Technical Question Raised by Team</th><th style="width:32%;">Mentor Decision</th><th style="width:40%;">How It Was Applied in OptionEdge</th></tr>
  </thead>
  <tbody>
    <tr>
      <td><b>1. Early Concatenation vs. Late Fusion:</b> How to combine 43 multi-modal features on 415–800 training rows without overfitting interaction noise?</td>
      <td>Isolate each domain into a compact, regularized specialist expert and learn convex combination weights strictly on an internal validation slice.</td>
      <td>Implemented <b>v4 Simplex Late-Fusion Stacking</b> across 4 experts (Price, Options, Macro, ViT-Net) with <code>w ≥ 0.08, ∑w = 1</code> fit on <code>val_idx</code>. Lifted 1d ROC-AUC to <code>0.5239</code> (5/5 folds &gt; 0.50), cut ECE to <code>0.0464</code>, and achieved Diebold-Mariano <code>p = 0.000771 ***</code> over v3.</td>
    </tr>
    <tr>
      <td><b>2. Naked Options vs. Risk-Managed Spreads:</b> How to eliminate exponential theta decay and election-day tail wipeouts?</td>
      <td>Switch to capped-loss 15–35 DTE vertical debit spreads paired with backward-looking India VIX sizing and a causal drawdown throttle.</td>
      <td>Upgraded <code>backtest/engine.py</code> to 15–35 DTE Bull Call &amp; Bear Put spreads (15 bps/side + 6.5% RBI T-Bill collateral) with <code>clip(0.06×14/VIX, 3%, 7.5%)</code> + <code>(-10%/-5%)</code> HWM throttle. Slashed Max DD from <code>-41.15% → -15.26%</code> while delivering <code>+55.83%</code> return &amp; <code>1.13</code> Calmar.</td>
    </tr>
    <tr>
      <td><b>3. Model Auditability:</b> How can risk teams verify both visual candlestick cues and tabular options drivers?</td>
      <td>Provide dual explainability—attention heatmaps for the vision branch plus exact Shapley values for tabular features without brittle approximation wrappers.</td>
      <td>Built native exact XGBoost TreeSHAP (<code>pred_contribs=True</code>, max additivity error <code>1.45×10<sup>-7</sup></code>) plus on-demand last-block ViT CLS attention overlays in Tab 1 of <code>app.py</code>.</td>
    </tr>
  </tbody>
</table>

{ph_meeting2}

<h2>3.4 Pre-Final Verification Check (26-11-2026 / 27-11-2026)</h2>
<div class="meta-box">
  <b>Date:</b> 26-11-2026 / 27-11-2026 &nbsp;|&nbsp; <b>Participants:</b> Manav Sutar (SingleCore Labs) &amp; Group TY_G_01 &nbsp;|&nbsp; <b>Focus:</b> Generalization, Edge Inference &amp; Automated Audit
</div>
<p>After reviewing the verified NIFTY 50 OOF metrics (<code>95.14%</code> Weekly Trend accuracy, <code>+55.83%</code> Vol-Scaled NSE vertical spreads, <code>p = 0.0043</code> McNemar significance), the mentor stipulated three pre-final acceptance conditions before final project sign-off:</p>
<ol>
  <li><b>Zero-Retuning Cross-Index Generalization (BANKNIFTY):</b> Replicate the entire pipeline on BANKNIFTY using 100% frozen NIFTY 50 hyperparameters, fold dates, and risk rules. During execution, the team discovered and repaired a critical upstream bug in <code>virain/chain.py</code> (line 107 hardcoded NIFTY spot onto BANKNIFTY strikes, yielding 0.0% liquid rows), restoring <b>41.50% liquid contract-days</b> (637,632 rows, 2.32 bp parity error, <code>r = 0.9359</code> IV–VIX correlation), achieving <code>92.14%</code> trend accuracy (<code>0.9775</code> AUC) and a <code>-39.91 pp</code> drawdown cut under VIX throttling.</li>
  <li><b>ONNX INT8 CPU Edge Optimization:</b> Export the end-to-end neural fusion model with baked Platt calibration to ONNX Dynamic INT8 for GPU-free CPU execution. Achieved <b>3.47× compression</b> (<code>21.16 → 6.11 MiB</code>) and <b>2.43–2.52× CPU speedup</b> (<code>6.75–12.55 ms</code>), resolving a hardware FP16 regression discovered on Turing TU117 GPUs.</li>
  <li><b>Automated Zero-Leakage Test Harness:</b> Provide a one-command verification runner (<code>verify_all.py</code>) executing mathematical future-perturbation causality proofs, Black-76 parity thresholds, SHAP additivity checks, and ONNX parity assertions. Delivered with <b>15/15 passing pytest suites</b> and <b>61/61 verified artifacts</b>.</li>
</ol>

<!-- ======================== SECTION 4 (PAGES 7-8) ======================== -->
<div class="page-break"></div>
<h1><span class="sec-idx">4.</span>Information Shared by the Company (Requirements &amp; Specification)</h1>

<h2>4.1 Summary of Company Requirements</h2>
<p>The table below consolidates every technical, quantitative, and engineering requirement specified by <b>{_esc(META['company'])}</b> (Mentor: <b>{_esc(META['mentor_name'])}</b>) across the scoping and review milestones.</p>

<table class="doc-tbl">
  <thead>
    <tr><th style="width:24%;">Requirement Topic</th><th>Requirement Specified by Sponsor Company</th></tr>
  </thead>
  <tbody>
    <tr><td><b>Core Objective</b></td><td>Design an auditable, zero-leakage multi-modal AI research terminal for Indian index options (NIFTY 50 and BANKNIFTY) combining candlestick computer vision with options microstructure and macro cues.</td></tr>
    <tr><td><b>Data &amp; Local Black-76 Math</b></td><td>Use official 5-year local NSE F&amp;O bhavcopy archives (zero paid options APIs). Recover forward prices model-free via put-call parity and solve implied volatility and full Greeks locally with strict liquidity filtering.</td></tr>
    <tr><td><b>Validation &amp; Leakage Rules</b></td><td>Enforce strict chronological expanding purged walk-forward splits (zero random shuffling). Apply strict <code>t-1</code> lag (<code>shift(1)</code>) to all global macro tickers closing after NSE 3:30 PM IST. Fit all scalers, PCA, and calibration strictly inside train/val slices.</td></tr>
    <tr><td><b>Multi-Modal Architecture</b></td><td>Fuse four distinct modalities: visual candlestick features (ViT + HOG), Black-76 options microstructure, price/candle technicals, and global macro/peer relative strength using regularized late fusion to prevent overfitting.</td></tr>
    <tr><td><b>Baselines &amp; Ablations</b></td><td>Benchmark multi-modal ensembles against persistence, majority class, unimodal experts (Price-only, Options-only, Macro-only, Visual-only), early concatenation (<code>v3</code>), and a controlled random-split leakage audit.</td></tr>
    <tr><td><b>Metrics &amp; Statistical Tests</b></td><td>Report Accuracy, F1, MCC, ROC-AUC, Brier Score, and ECE across 1-day, weekly trend, and 5-day horizons. Validate gains with paired Exact McNemar, Newey-West Diebold-Mariano, and Circular Block-Bootstrap tests—reporting non-significant CIs honestly.</td></tr>
    <tr><td><b>Trading Feasibility &amp; Risk Controls</b></td><td>Replace naive daily spot flipping with actual historical 15–35 DTE NSE vertical debit spreads incorporating realistic slippage (15–35 bps/side), T-Bill collateral yield, causal VIX sizing, HWM drawdown throttling, named Indian crash audits, and a multi-parameter stress grid.</td></tr>
    <tr><td><b>Dual Explainability</b></td><td>Provide both visual explanation (ViT self-attention overlay on candlestick charts) and exact tabular feature attribution (TreeSHAP with verified additivity error &lt; 10<sup>-4</sup>) per trading session.</td></tr>
    <tr><td><b>Edge Deployment</b></td><td>Export and quantize the neural fusion branch to ONNX FP16/INT8 for sub-15 ms CPU inference without GPU hardware dependency, verifying probability parity against PyTorch FP32.</td></tr>
    <tr><td><b>Deliverables &amp; Audit</b></td><td>Deliver an interactive multi-tab Streamlit research terminal with live market scoring, a reproducible verification script (<code>verify_all.py</code>) passing automated causality tests, full documentation, and demo walkthrough.</td></tr>
  </tbody>
</table>

<h2>4.2 Industry Requirement Specification Summary</h2>
<div class="callout navy">
  <div class="callout-title">SingleCore Labs — Sponsored Project Technical Specification (Ref: SCL/VIT-AIDS/2026-27/TY_G_01)</div>
  <p style="margin-bottom:5pt;"><b>Scope Statement:</b> Construct a self-contained quantitative research platform capable of end-to-end daily options analytics across India's two benchmark equity indices (NIFTY 50 and BANKNIFTY) covering 2021–2026 historical NSE F&amp;O data and live Yahoo Finance sessions.</p>
  <p style="margin-bottom:5pt;"><b>Mandatory Engineering Guardrails:</b></p>
  <ul style="margin-bottom:5pt;">
    <li><b>Zero Look-Ahead Guarantee:</b> Perturbing future spot returns, signals, or VIX values after arbitrary date <code>t</code> must yield bit-for-bit identical positions and equity curves on days <code>0..t</code>.</li>
    <li><b>No Cherry-Picking Across Assets:</b> Hyperparameters, walk-forward dates, spread DTE selection, and drawdown-throttle rules finalized on NIFTY 50 must transfer frozen to BANKNIFTY with transparent reporting of both strengths and limitations.</li>
    <li><b>Reproducibility &amp; Edge Readiness:</b> All figures, tables, backtests, and SQLite telemetry must be reproducible from local scripts, and the deployed ONNX INT8 binary must remain under 10 MiB with verified CPU latency speedup over PyTorch FP32.</li>
  </ul>
  <p style="margin-bottom:0;"><b>Acceptance Gate:</b> Automated pass of all verification suites (<code>verify_all.py</code> + <code>pytest</code>), visual review of the 5-tab Streamlit terminal, and submission of the complete code repository, Proof of Work report, and recorded demo walkthrough.</p>
</div>

<!-- ======================== SECTION 5 (DEDICATED PAGE) ======================== -->
<div class="page-break"></div>
<h1><span class="sec-idx">5.</span>Sponsorship Letter</h1>
<p>The official industry sponsorship confirmation letter issued by <b>{_esc(META['company'])}</b> endorsing Group <b>{_esc(META['group_no'])}</b> ({_esc(META['department'])}, {_esc(META['institution'])}) is attached below.</p>
{ph_sponsorship}

<!-- ======================== SECTION 6 (PAGES 10-14) ======================== -->
<div class="page-break"></div>
<h1><span class="sec-idx">6.</span>Our Work: Approach, Architecture and Implementation</h1>

<h2>6.1 How We Worked (8-Stage Engineering Execution)</h2>
<table class="doc-tbl">
  <thead>
    <tr><th style="width:22%;">Execution Stage</th><th>Engineering &amp; Research Work Completed by Group TY_G_01</th></tr>
  </thead>
  <tbody>
    <tr><td><b>Stage 1: Scoping &amp; Data Ingestion</b></td><td>Ingested 5 years of official local NSE F&amp;O bhavcopy archives (2021-12-03 to 2026-12-02, 1,228 trading sessions), spot OHLC, India VIX, and global macro tickers with strict calendar alignment and 0.000% post-merge nulls.</td></tr>
    <tr><td><b>Stage 2: Black-76 Math &amp; Macro Alignment</b></td><td>Implemented model-free put-call parity forward recovery (<code>r = 6.5%</code>) and vectorized 64-step bisection IV/Greeks. Diagnosed and repaired the upstream <code>virain/chain.py</code> spot-join bug on BANKNIFTY (restoring <code>0.0% → 41.50%</code> liquidity). Enforced <code>shift(1)</code> lag on all 6 global macro feeds.</td></tr>
    <tr><td><b>Stage 3: Chart Rendering &amp; Feature Engineering</b></td><td>Rendered strictly backward 30-bar 224×224 dark plain OHLC charts (1,190 aligned days per index after 30-bar warmup and 5d label horizon), extracted frozen <code>vit_tiny_patch16_224</code> (192d) + Dalal-Triggs HOG (1,764d) descriptors, and engineered 55 causal features.</td></tr>
    <tr><td><b>Stage 4: Purged WF &amp; 4-Modality Modeling</b></td><td>Constructed 5 chronological expanding purged folds (700 OOF days: 2024-01-16 to 2026-11-25, 1d/5d purge gaps). Trained 4 compact domain specialists and implemented <b>v4 Simplex Late Fusion</b> with monotonic Platt calibration strictly on <code>val_idx</code>.</td></tr>
    <tr><td><b>Stage 5: Multi-Task &amp; Statistical Auditing</b></td><td>Trained Task A (1d), Task B (Weekly Trend Regime), and Task C (5d Significant Swings) models. Built controlled random-split leakage audit (+10.4 pp mirage AUC) and formal Exact McNemar, Newey-West Diebold-Mariano, and Circular Block-Bootstrap suites.</td></tr>
    <tr><td><b>Stage 6: Real-NSE Spread Backtest &amp; Crashes</b></td><td>Built real historical 15–35 DTE vertical debit spread engine (15 bps/side slippage + 6.5% RBI T-Bill idle yield) with causal VIX sizing and <code>(-10%/-5%)</code> HWM throttle. Executed 30-point stress grid, named Indian crash audits, and frozen-rule BANKNIFTY transfer.</td></tr>
    <tr><td><b>Stage 7: ONNX INT8 &amp; Dual Explainability</b></td><td>Exported Fold-5 <code>OptionEdgeV3Net</code> with baked Platt layer to ONNX FP32/FP16/Dynamic INT8 (6.11 MiB, 3.47× compression). Built native exact XGBoost TreeSHAP (additivity error <code>1.45×10<sup>-7</sup></code>) and on-demand ViT CLS attention overlays.</td></tr>
    <tr><td><b>Stage 8: 5-Tab Terminal &amp; 15/15 Verification</b></td><td>Engineered minimalist dual-index Streamlit terminal (<code>app.py</code>) with <code>@st.fragment</code> updates, live <code>yfinance</code> scoring (<code>inference_opt/live_session.py</code>), SQLite telemetry, 300-DPI paper assets, and 15/15 passing <code>pytest</code> checks via <code>verify_all.py</code>.</td></tr>
  </tbody>
</table>

<h2>6.2 Company Requirement vs. What We Delivered (Compliance Matrix)</h2>
<table class="doc-tbl compact allow-break">
  <thead>
    <tr><th style="width:5%;text-align:center;">#</th><th style="width:34%;">Company Requirement</th><th>Verified OptionEdge Deliverable</th></tr>
  </thead>
  <tbody>
    <tr><td style="text-align:center;">1</td><td>5-year local NSE F&amp;O options pipeline (zero paid APIs)</td><td>Processed 2.08M liquid NIFTY 50 &amp; 637.6K liquid BANKNIFTY contract-days (2021–2026) from local NSE bhavcopy archives.</td></tr>
    <tr><td style="text-align:center;">2</td><td>Model-free Black-76 pricing &amp; full Greeks</td><td>Put-call parity forward recovery (1.75 bp NIFTY / 2.32 bp BANKNIFTY median error) + 64-step bisection IV (max err 2.09×10<sup>-11</sup>).</td></tr>
    <tr><td style="text-align:center;">3</td><td>Zero-leakage global macro alignment</td><td>All 6 non-Indian tickers strictly shifted by 1 NSE session (<code>*_lag1</code>), verified by automated pytest causality test.</td></tr>
    <tr><td style="text-align:center;">4</td><td>Purged chronological walk-forward splits</td><td>Fixed 5 expanding folds (<code>results/walk_forward_splits.json</code>) covering 700 unseen OOF days with 1d/5d purge gaps.</td></tr>
    <tr><td style="text-align:center;">5</td><td>4-Modality visual + tabular fusion</td><td>Frozen ViT-Tiny + HOG + Black-76 Options + Price Technicals + Lagged Macro fused via v4 Simplex Late Fusion (5/5 folds AUC &gt; 0.50).</td></tr>
    <tr><td style="text-align:center;">6</td><td>Multi-horizon prediction heads</td><td>Task A 1d (0.5239 AUC), Task B Weekly Trend (95.14% Acc / 0.9821 AUC), Task C 5d Swings (55.92% Acc on 397 moves).</td></tr>
    <tr><td style="text-align:center;">7</td><td>Baselines, ablations &amp; leakage proof</td><td>Full 8-model ablation table + Controlled Leakage Audit reproducing +10.4 pp random-shuffle mirage inflation.</td></tr>
    <tr><td style="text-align:center;">8</td><td>Formal paired statistical testing</td><td>12 paired tests (Exact McNemar <code>p=0.0043 **</code>, Diebold-Mariano <code>p=1.35×10<sup>-6</sup> ***</code> &amp; <code>0.00077 ***</code>, 5K Block-Bootstrap).</td></tr>
    <tr><td style="text-align:center;">9</td><td>Real NSE vertical spread execution</td><td>Actual 15–35 DTE Bull Call &amp; Bear Put spreads (70 NIFTY / 72 BANKNIFTY trades) with 15 bps/side slippage + 6.5% T-Bill cash yield.</td></tr>
    <tr><td style="text-align:center;">10</td><td>Causal volatility &amp; drawdown risk control</td><td>VIX-targeted sleeve + <code>(-10%/-5%)</code> HWM throttle cutting NIFTY Max DD <code>-41.15% → -15.26%</code> and BANKNIFTY DD by <code>-39.91 pp</code>.</td></tr>
    <tr><td style="text-align:center;">11</td><td>Stress grid &amp; named crash audits</td><td>30-point Sleeve × Slippage grid (all 15 NIFTY cells +44% to +61%) + June 4 Election &amp; Oct 2024–Feb 2025 FII selloff audits.</td></tr>
    <tr><td style="text-align:center;">12</td><td>Frozen-rule cross-index validation</td><td>Zero-retuning transfer to BANKNIFTY (92.14% Trend, 0.9775 AUC, 4/5 Top SHAP = Options) with honest short-spread disclosure.</td></tr>
    <tr><td style="text-align:center;">13</td><td>Dual visual + exact tabular explainability</td><td>On-demand ViT CLS attention overlays + exact native TreeSHAP (max additivity error <code>1.45×10<sup>-7</sup></code> NIFTY / <code>4.47×10<sup>-8</sup></code> BANKNIFTY).</td></tr>
    <tr><td style="text-align:center;">14</td><td>ONNX INT8 GPU-free edge optimization</td><td>6.11 MiB INT8 binary (3.47× smaller, 2.43–2.52× CPU speedup, 6.75–12.55 ms, Pearson parity <code>r = 0.9560–0.9940</code>).</td></tr>
    <tr><td style="text-align:center;">15</td><td>Interactive terminal &amp; automated QA suite</td><td>5-tab Streamlit terminal (<code>app.py</code>) + live <code>yfinance</code> mode + <code>verify_all.py</code> passing 61/61 artifacts, 7/7 SQLite tables, 15/15 pytest.</td></tr>
  </tbody>
</table>

<div class="page-break"></div>
<h2>6.3 System Architecture</h2>
<p>Figure 6.1 illustrates the complete seven-layer architecture of <b>OptionEdge</b>, tracing strict chronological information flow from raw local NSE F&amp;O bhavcopy archives through Black-76 option pricing, four-modality feature extraction, purged walk-forward simplex late fusion, dual explainability, ONNX INT8 compression, causal vertical-spread execution, and the 5-tab Streamlit research terminal.</p>

<div class="fig-box tall-fig">
  <img src="{fig_arch}" alt="OptionEdge System Architecture">
  <div class="fig-cap"><b>Figure 6.1:</b> End-to-End Multi-Modal System Architecture of OptionEdge showing zero-leakage chronological progression across data ingestion, Black-76 pricing, 4 modality branches, v4 Simplex Late Fusion, dual explainability, ONNX INT8 CPU deployment, causal vertical-spread risk control, and the 5-tab Streamlit terminal.</div>
</div>

<table class="doc-tbl compact">
  <thead>
    <tr><th style="width:22%;">Architecture Layer</th><th style="width:40%;">Core Modules &amp; Key Repository Files</th><th>Primary Output / Role</th></tr>
  </thead>
  <tbody>
    <tr><td><b>Data &amp; Black-76 Engine</b></td><td><code>data/banknifty_chain_builder.py</code>, <code>data/processed/</code></td><td>Solved 2021–2026 NSE option chains with parity forward, 64-step IV &amp; Greeks</td></tr>
    <tr><td><b>Feature &amp; Chart Pipeline</b></td><td><code>features/dataset.parquet</code>, <code>features/banknifty_dataset.parquet</code>, <code>charts/w30_plain/</code></td><td>1,190 aligned sessions × 55 causal features + 224×224 30-bar candlestick PNGs</td></tr>
    <tr><td><b>Multi-Modal &amp; WF Models</b></td><td><code>models/walk_forward.py</code>, <code>models/multimodal_architectures.py</code>, <code>ensemble/fusion_v3.py</code></td><td>5 purged folds, 4 domain specialists, v4 Simplex Late Fusion, Trend &amp; 5d Swing heads</td></tr>
    <tr><td><b>Explainability &amp; Stat Suite</b></td><td><code>models/explainability.py</code>, <code>models/stat_tests.py</code>, <code>models/leakage_audit.py</code></td><td>Exact TreeSHAP parquets, ViT CLS attention overlays, 12 paired statistical tests</td></tr>
    <tr><td><b>Real NSE Spread Backtest</b></td><td><code>backtest/engine.py</code>, <code>results/real_option_trades_volscaled.csv</code></td><td>15–35 DTE vertical spread blotters, VIX/HWM risk curves, 30-pt stress grid</td></tr>
    <tr><td><b>ONNX Edge &amp; Live Mode</b></td><td><code>inference_opt/export_and_quantize.py</code>, <code>inference_opt/live_session.py</code></td><td>6.11 MiB ONNX INT8 models + on-demand live Yahoo Finance inference (~9 ms)</td></tr>
    <tr><td><b>UI Terminal &amp; QA Suite</b></td><td><code>app.py</code>, <code>verify_all.py</code>, <code>tests/test_pipeline.py</code>, <code>option_edge.db</code></td><td>5-tab dual-index Streamlit terminal, SQLite telemetry, 15/15 automated pytest suite</td></tr>
  </tbody>
</table>

<h2>6.4 Data Pipeline and Local Black-76 Options Math</h2>
<p>Standard Black-Scholes option pricing requires assuming an unobservable continuous dividend yield on spot index levels. OptionEdge instead implements the institutional <b>Black-76 futures/forward pricing model</b>. For every trading date <code>t</code> and expiry <code>T</code>, near-ATM liquid call-put pairs (<code>|K/S − 1| ≤ 10%</code>, <code>contracts &gt; 0</code>) recover the exact market-implied expiry forward price via median put-call parity: <code>F = median(K + e<sup>rτ</sup>(C(K) − P(K)))</code> with <code>r = 6.5%</code> (RBI T-Bill benchmark). Implied volatility is then inverted via vectorized <b>64-step bisection</b> on <code>[1e-4, 5.0]</code> (eliminating Newton-Raphson divergence on deep OTM strikes where vega approaches zero), yielding analytical spot-adjusted Greeks (<code>delta_s</code>, <code>gamma_s</code>, <code>vega</code>, <code>theta</code>, <code>rho</code>, <code>vanna</code>, <code>vomma</code>).</p>

<div class="callout green">
  <div class="callout-title">Key Engineering Discovery: Upstream BANKNIFTY 0.0% Liquidity Defect Repaired</div>
  <p style="margin-bottom:0;">Audit of the upstream options dataset revealed <b>0.0% liquid rows</b> on BANKNIFTY. Source inspection of <code>virain/chain.py</code> (line 107) pinpointed a hardcoded <code>spot_mod.load("NIFTY")</code> call that erroneously joined NIFTY spot (~23,743) onto BANKNIFTY strikes (~51,439), causing <code>K/S ≈ 2.16</code> to fail the ±10% parity band on 100% of expiries. Our isolated builder (<code>data/banknifty_chain_builder.py</code>) replaced the join with authentic <code>^NSEBANK</code> OHLC, restoring <b>41.50% liquidity</b> (637,632 / 1,536,610 contract-days) with <b>2.32 bp</b> median forward error (+0.00 bp bias), <b>2.09×10<sup>-11</sup></b> max re-pricing error, and <b>r = 0.9359</b> IV–VIX correlation—remaining completely stable even after SEBI discontinued BANKNIFTY weekly expiries in Nov 2024 (Pre-Nov24: 41.0%, Post-Nov24: 42.7%).</p>
</div>

<table class="doc-tbl compact">
  <thead>
    <tr><th>Dataset Validation Metric (2021-12-03 → 2026-12-02)</th><th class="num">NIFTY 50</th><th class="num">BANKNIFTY (Repaired)</th></tr>
  </thead>
  <tbody>
    <tr><td>Total Solved / Liquid Contract-Days</td><td class="num">2,078,348 (liquid)</td><td class="num">1,536,610 (637,632 liquid)</td></tr>
    <tr><td>Liquid Contract Share (strict <code>contracts&gt;0, oi&gt;0, parity</code>)</td><td class="num">57.20%</td><td class="num">41.50%</td></tr>
    <tr><td>Median Put-Call Parity Forward vs. Futures Error</td><td class="num">1.75 bp</td><td class="num">2.32 bp (+0.00 bp bias)</td></tr>
    <tr><td>30-Day ATM Implied Volatility vs. India VIX Correlation (<code>r</code>)</td><td class="num">0.9728</td><td class="num">0.9359</td></tr>
    <tr><td>Aligned Daily Engineered Sessions (30-Bar Warmup, 0.000% Nulls)</td><td class="num">1,190 days</td><td class="num">1,190 days (1-to-1 dates)</td></tr>
    <tr><td>Global Macro Feeds (<code>^GSPC, ^IXIC, ^VIX, INR=X, BZ=F, ^TNX</code>)</td><td class="num">Strict <code>shift(1)</code></td><td class="num">Strict <code>shift(1)</code></td></tr>
  </tbody>
</table>

<div class="fig-box">
  <img src="{fig_iv}" alt="Cross-Index Black-76 IV Smile Validation">
  <div class="fig-cap"><b>Figure 6.2:</b> Independent Black-76 validation across NIFTY 50 (left) and repaired BANKNIFTY (right) 20–40 DTE liquid OTM chains. Both indices exhibit textbook equity-index negative skew, sub-2.5 bp forward parity agreement, and &gt;0.93 correlation with India VIX.</div>
</div>

<h2>6.5 Zero-Leakage Purged Walk-Forward Validation</h2>
<p>Every model in OptionEdge is evaluated across <b>5 expanding chronological walk-forward folds</b> stored immutably in <code>results/walk_forward_splits.json</code>, yielding exactly <b>700 strictly unseen out-of-sample test sessions</b> (<code>2024-01-16</code> to <code>2026-11-25</code>, 140 test days per fold). Inside every fold, strict temporal isolation is enforced: (i) feature scalers, PCA projections, and training-only denoising (<code>|ret| ≥ 0.20%</code>) fit strictly on <code>fit_idx</code>; (ii) early stopping, monotonic Platt calibration, and v4 simplex ensemble weights fit strictly on chronological internal <code>val_idx</code>; and (iii) a strict <b>purge gap</b> (<code>1 day</code> for 1d/trend targets, <code>5 days</code> for 5d breakout targets) separates train/val from <code>test_idx</code>.</p>

<div class="fig-box">
  <img src="{fig_wf}" alt="Purged Walk-Forward Timeline and Controlled Leakage Audit">
  <div class="fig-cap"><b>Figure 6.3:</b> (a) Five-fold expanding purged walk-forward timeline covering 2022–2026 with zero overlap. (b) Controlled Leakage Audit proving that replacing our purged split with random 80/20 shuffling inflates identical features by +7.3 to +10.4 pp ROC-AUC purely via overlapping-window leakage.</div>
</div>

<p><b>Automated 15/15 Causality Verification Suite (<code>verify_all.py</code> &amp; <code>tests/test_pipeline.py</code>):</b> Beyond visual audits, OptionEdge enforces mathematical zero-leakage proofs via automated <code>pytest</code> checks covering: strict chronological fold ordering &amp; purge gaps, strict <code>shift(1)</code> global macro verification, turnover-accurate slippage monotonicity, <b>future-perturbation causality proofs</b> (scrambling all future returns, signals, and India VIX after cutoff date <code>t</code> leaves positions and equity on days <code>0..t</code> bit-for-bit identical on both NIFTY 50 and BANKNIFTY), exact TreeSHAP additivity (&lt; 10<sup>-4</sup>), ONNX INT8 live parity, and offline unit tests for <code>live_session.py</code>.</p>

<h2>6.6 Multi-Modal Modeling, Dual Explainability, Risk Engine &amp; Stack</h2>
<p><b>(a) Four-Modality Specialists &amp; v4 Simplex Late Fusion:</b> Rather than concatenating 43 correlated features into one noisy learner, OptionEdge trains four compact, strongly regularized domain experts—<b>Price Technicals</b> (6 core features), <b>Black-76 Options Microstructure</b> (9 core features), <b>Global Macro &amp; Peer RS</b> (14 features), and the ONNX-exportable neural net <b>OptionEdgeV3Net</b> (Frozen ViT-Tiny 192d + Top-20 tabular features)—and learns non-negative L2-regularized simplex weights strictly on inner <code>val_idx</code> (<code>w ≥ 0.08, ∑w = 1</code>). Across all five folds, mean weights remained well-balanced: <b>28.1% ViT-Net, 25.5% Price, 24.0% Macro, and 22.4% Options</b>.</p>

<p><b>(b) Dual Explainability (ViT CLS Self-Attention + Exact TreeSHAP):</b> For the vision branch, OptionEdge extracts last-block multi-head CLS self-attention weights from <code>OptionEdgeV3Net</code> and overlays them onto the 30-bar candlestick chart on demand (Figure 6.4). For the tabular domain, native XGBoost TreeSHAP (<code>pred_contribs=True</code>) verifies exact Shapley additivity across all 140 Fold-5 OOF days (max error <code>1.453×10<sup>-7</sup></code> on NIFTY 50 and <code>4.470×10<sup>-8</sup></code> on BANKNIFTY).</p>

<div class="pair-grid">
  <div>
    <img src="{fig_candle}" alt="30-Bar Plain Candlestick Input">
    <div class="fig-cap" style="text-align:center;"><b>Figure 6.4(a):</b> Causal [t-29..t] 224×224 plain 30-bar OHLC input.</div>
  </div>
  <div>
    <img src="{fig_attn}" alt="ViT CLS Self-Attention Overlay">
    <div class="fig-cap" style="text-align:center;"><b>Figure 6.4(b):</b> On-demand last-block ViT-Tiny CLS attention overlay.</div>
  </div>
</div>

<p><b>(c) Institutional Risk Engine (15–35 DTE Vertical Spreads + Causal Throttle):</b> Bullish signals enter a <b>Bull Call Spread</b> (Long ATM CE + Short ~2% OTM CE) and confirmed bearish signals enter a <b>Bear Put Spread</b> (Long ATM PE + Short ~2% OTM PE) selected from actual historical 15–35 DTE liquid NSE chains, rolling cleanly at <code>DTE ≤ 4</code> with realistic <code>15 bps/side</code> slippage and <code>6.5% p.a.</code> RBI T-Bill yield on unencumbered collateral. Entry allocation uses strictly backward-looking India VIX sizing <code>base = clip(0.06 × 14.0 / VIX<sub>t</sub>, 0.03, 0.075)</code> multiplied by a causal HWM drawdown throttle (halving size whenever trailing drawdown reaches <code>≤ -10%</code> until recovery above <code>-5%</code>).</p>

<p><b>(d) Deployment &amp; Engineering Stack:</b></p>
<table class="doc-tbl compact">
  <thead>
    <tr><th style="width:24%;">Layer</th><th>Technologies &amp; Hardware Specifications</th></tr>
  </thead>
  <tbody>
    <tr><td><b>Core ML &amp; Vision</b></td><td>Python 3.14.5, PyTorch (CUDA 12.x on NVIDIA GeForce GTX 1650 4GB Turing TU117 &amp; x86-64 CPU), <code>timm</code> (<code>vit_tiny_patch16_224</code>), scikit-image (HOG), XGBoost, LightGBM / scikit-learn</td></tr>
    <tr><td><b>Quant &amp; Statistics</b></td><td>Vectorized NumPy/SciPy Black-76 solver, Exact Native TreeSHAP, Exact McNemar, Newey-West Diebold-Mariano, Circular Block-Bootstrap (<code>B=5,000, L=5</code>)</td></tr>
    <tr><td><b>Edge &amp; Application</b></td><td>ONNX Runtime Dynamic INT8 (CPUExecutionProvider), Streamlit 1.68 (<code>@st.fragment</code>), Plotly, SQLite (<code>option_edge.db</code>), <code>yfinance</code>, <code>pytest</code> (15/15 passing)</td></tr>
  </tbody>
</table>

<!-- ======================== SECTION 7 (PAGES 15-19) ======================== -->
<div class="page-break"></div>
<h1><span class="sec-idx">7.</span>Results and Evaluation</h1>

<h2>7.1 Multi-Task Performance &amp; Cross-Index Generalization (Frozen Rules)</h2>
<p>To prove genuine out-of-sample generalization without hyperparameter cherry-picking, 100% of NIFTY 50 model architectures, regularization parameters, 5 walk-forward split dates, 15–35 DTE spread rules, and VIX drawdown-throttle thresholds were transferred untouched to <b>BANKNIFTY</b>. Across 700 unseen OOF sessions, <b>Task B (Weekly Trend Regime)</b> achieved <b>95.14% accuracy / 0.9821 ROC-AUC</b> on NIFTY 50 (capturing <b>37.5%</b> [18/48] of turning-point reversals with <b>0.5143 Reversal Trigger F1</b> vs. <code>0.0000</code> for persistence; Exact McNemar <code>p = 0.004344 **</code>) and transferred strongly to BANKNIFTY at <b>92.14% accuracy / 0.9775 ROC-AUC</b> (Diebold-Mariano <code>p = 0.00048 ***</code>, Reversal Trigger F1 <code>0.2667</code>). On <b>Task C (5-Day Significant Swings, |ret| ≥ 1%)</b>, <code>swing_fusion_v3</code> achieved <b>55.92% accuracy, 0.5995 F1, and 0.5493 ROC-AUC</b> across 397 NIFTY 50 breakout events.</p>

<table class="doc-tbl compact">
  <thead>
    <tr><th style="width:24%;">Category</th><th style="width:36%;">Verified Out-of-Sample Metric (700 OOF Days)</th><th class="num" style="width:20%;">NIFTY 50</th><th class="num" style="width:20%;">BANKNIFTY (Frozen)</th></tr>
  </thead>
  <tbody>
    {cross_html}
  </tbody>
</table>

<div class="fig-box">
  <img src="{fig_trend}" alt="Weekly Trend ROC-AUC and Reversal Trigger F1">
  <div class="fig-cap"><b>Figure 7.1:</b> Task B Weekly Trend Regime ROC-AUC (left) and Turning-Point Reversal Anticipation F1 (right) across NIFTY 50 and BANKNIFTY. Persistence scores 0.000 on reversals by definition, whereas OptionEdge anticipates regime transitions on both indices with Diebold-Mariano calibration significance p &lt; 0.001.</div>
</div>

<h2>7.2 Four-Modality Ablation, Feature Importance &amp; Statistical Significance</h2>
<p>Table 7.2 evaluates single-modality experts against early concatenation (<code>hybrid_fusion_v3</code>) and <b>v4 Simplex Late Fusion</b> on the hardest Task A (next-day direction) horizon. Concatenating 43 features directly overfit small-sample noise (<code>0.4995</code> AUC, <code>0.0857</code> ECE). Regularized v4 Simplex Late Fusion lifted multi-modal ROC-AUC to <b>0.5239</b> (above 0.50 across all 5/5 folds), halved calibration error (<code>0.0857 → 0.0464</code> ECE), and delivered a statistically significant Brier improvement over v3 (Diebold-Mariano <code>p = 0.000771 ***</code>).</p>

<table class="doc-tbl compact">
  <thead>
    <tr><th>Model</th><th>Modality Configuration</th><th class="num">Acc</th><th class="num">F1</th><th class="num">MCC</th><th class="num">AUC</th><th class="num">Brier</th><th class="num">ECE</th></tr>
  </thead>
  <tbody>
    {abl_html}
  </tbody>
</table>

<div class="fig-box">
  <img src="{fig_shap}" alt="Simplex Fusion Weights and Exact TreeSHAP Importance">
  <div class="fig-cap"><b>Figure 7.2:</b> (a) Balanced fold-by-fold v4 simplex weights fit strictly on inner validation slices (mean: 28.1% ViT-Net, 25.5% Price, 24.0% Macro, 22.4% Options). (b–c) Exact Fold-5 global Mean-|SHAP| attributions demonstrating strong reliance on Black-76 options skew, PCR, and gamma across both NIFTY 50 and BANKNIFTY (4 of Top-5 BANKNIFTY drivers are options features).</div>
</div>

<h3>Formal Paired Statistical Significance Tests (700 NIFTY 50 OOF Days)</h3>
<p>All classification and portfolio claims were audited using three autocorrelation-aware paired statistical tests. Classification and probability calibration gains achieve strong statistical significance (<code>p &lt; 0.01</code> to <code>p &lt; 0.001</code>). Consistent with Lo (2002), 2.8 years (700 sessions) of daily portfolio returns naturally produces wide circular block-bootstrap confidence intervals for Sharpe/CAGR differences, which we report transparently as <code>ns</code>.</p>

<table class="doc-tbl compact">
  <thead>
    <tr><th>Test</th><th>Paired Comparison</th><th>Metric</th><th class="num">Diff</th><th class="num">95% CI</th><th class="num">p-value</th><th>Sig.</th></tr>
  </thead>
  <tbody>
    {stat_html}
  </tbody>
</table>

<div class="page-break"></div>
<h2>7.3 Institutional Real-NSE Vertical Spread Backtest, Crash Audits &amp; Stress Grid</h2>
<p>Routing causal OOF regime and swing signals into actual historical 2024–2026 liquid <b>15–35 DTE NIFTY 50 vertical debit spreads</b> (70 completed trades, 15 bps/side slippage, 6.5% p.a. RBI T-Bill collateral yield) dramatically outperforms both naive daily flipping (<code>prev_direction_baseline</code>: <code>-25.67%</code>) and NIFTY 50 Buy &amp; Hold (<code>+17.42%</code>, <code>0.487</code> Sharpe, <code>-15.77%</code> Max DD). Adding causal VIX volatility targeting and the <code>(-10%/-5%)</code> HWM drawdown throttle (<code>real_nse_option_spread_volscaled_v4</code>) delivers <b>+55.83% total return (+17.32% CAGR), 0.874 Sharpe, 1.321 Sortino, 1.135 Calmar, and -15.26% Max Drawdown</b>—beating Buy &amp; Hold across every risk and return metric simultaneously while slashing flat-sleeve drawdown from <code>-41.15% → -15.26%</code>.</p>

<table class="doc-tbl compact">
  <thead>
    <tr><th>Strategy (NIFTY 50, 700 OOF Days)</th><th class="num">Cost</th><th class="num">Total Ret</th><th class="num">CAGR</th><th class="num">Sharpe</th><th class="num">Sortino</th><th class="num">Max DD</th><th class="num">Calmar</th><th class="num">Trades</th></tr>
  </thead>
  <tbody>
    {bt_html}
  </tbody>
</table>

<div class="fig-box">
  <img src="{fig_eq}" alt="NIFTY 50 Equity and Underwater Drawdown">
  <div class="fig-cap"><b>Figure 7.3:</b> Out-of-sample 700-day cumulative equity and underwater drawdown for NIFTY 50 with shaded Indian crash windows. Vol-Scaled Real NSE Vertical Spreads dominate NIFTY 50 Buy &amp; Hold across both return and drawdown control.</div>
</div>

<div class="callout green">
  <div class="callout-title">Real Historical Crash Proof: June 4, 2024 Election Shock &amp; Oct 2024–Feb 2025 FII Selloff</div>
  <ul style="margin-bottom:0;">
    <li><b>June 4, 2024 Election Volatility Shock (NIFTY Trade #8: 2024-05-16 → 2024-06-04):</b> Pre-result India VIX spike combined with the causal HWM drawdown throttle automatically scaled entry allocation from <b>10.0% down to 2.1%</b>, compressing single-trade portfolio loss from <b>-5.54% to just -1.16%</b> (window Max DD <code>-2.35%</code> vs. <code>-10.78%</code> unthrottled).</li>
    <li><b>Oct 2024 – Feb 2025 FII Correction:</b> While NIFTY 50 Buy &amp; Hold fell <b>-14.67%</b> (Max DD <code>-15.65%</code>), Vol-Scaled Real NSE Spreads generated <b>+44.17%</b> at less than half the drawdown (<code>-7.05%</code>), and Trend-Shield reduced equity drawdown by nearly 10 percentage points (<code>-5.99%</code>).</li>
  </ul>
</div>

<h3>Named Historical Indian Crash-Window Audit (NIFTY 50 &amp; BANKNIFTY)</h3>
<table class="doc-tbl compact">
  <thead>
    <tr><th>Index</th><th>Historical Shock Window</th><th>Strategy</th><th class="num">Win Ret</th><th class="num">Win Max DD</th><th class="num">Ann. Vol</th></tr>
  </thead>
  <tbody>
    {crash_html}
  </tbody>
</table>

<h3>15-Cell NIFTY 50 Parameter Stability Plateau (Sleeve 4%–8% × Slippage 15–35 bps/side)</h3>
<p>To eliminate parameter cherry-picking, all 70 real NSE spreads were re-simulated across 5 base VIX-targeted sleeves (4%–8%) and 3 extreme one-way slippage tiers (15, 25, 35 bps/side). Every single cell on the NIFTY 50 surface remains strongly profitable (<b>+44.14% to +60.92% return, 0.76–0.97 Sharpe, 0.91–1.27 Calmar</b>) with strictly monotonic cost degradation:</p>

<table class="doc-tbl compact">
  <thead>
    <tr><th>Base Sleeve</th><th class="num">15 bps (Ret / SR / Calmar)</th><th class="num">25 bps (Ret / SR / Calmar)</th><th class="num">35 bps (Ret / SR / Calmar)</th><th class="num">Max DD (15 bps)</th></tr>
  </thead>
  <tbody>
    {stress_html}
  </tbody>
</table>

<div class="fig-box">
  <img src="{fig_stress}" alt="30-Point Stress Plateau Heatmap">
  <div class="fig-cap"><b>Figure 7.4:</b> NIFTY 50 Sharpe Ratio and Calmar Ratio across Base VIX-Targeted Sleeve (4%–8%) × Extreme Slippage Stress (15–35 bps/side), confirming a wide, smooth robustness plateau centered cleanly on the 6% default.</div>
</div>

<div class="page-break"></div>
<h2>7.4 ONNX INT8 Edge Deployment Benchmark</h2>
<p>We exported the Fold-5 end-to-end <code>OptionEdgeV3Net</code> (Frozen ViT-Tiny + Top-20 tabular fusion + baked monotonic Platt calibration layer) to single-file ONNX FP32 (opset 17), mixed-precision ONNX FP16 (LayerNorm/Softmax retained in FP32 with topological sorting), and <b>ONNX Dynamic INT8</b> (QInt8 MatMul/Gemm quantization). Benchmarks were run solo across all 140 unseen Fold-5 days on our consumer workstation (NVIDIA GeForce GTX 1650 + x86-64 CPU):</p>

<table class="doc-tbl compact">
  <thead>
    <tr><th>Runtime Variant</th><th>Index</th><th>Prec.</th><th class="num">Size</th><th class="num">Comp.</th><th class="num">B=1 Mean</th><th class="num">B=1 P95</th><th class="num">Speedup</th><th class="num">F5 Acc / F1</th></tr>
  </thead>
  <tbody>
    {onnx_html}
  </tbody>
</table>

<div class="callout">
  <div class="callout-title">Key Hardware Insight: NVIDIA GTX 1650 (Turing TU117, No Tensor Cores) vs. ONNX INT8 CPU</div>
  <p style="margin-bottom:0;">Because the GTX 1650 uses the Turing TU117 silicon without dedicated FP16 Tensor Cores, PyTorch CUDA AMP FP16 incurs casting overhead and runs <i>slower</i> than native CUDA FP32 (<code>15.92 ms</code> vs. <code>11.14 ms</code> on NIFTY 50). By contrast, <b>ONNX Dynamic INT8 on CPU</b> shrinks the artifact <b>3.47×</b> (<code>21.16 → 6.11 MiB</code>) and achieves <b>2.43× speedup</b> (<code>12.55 ms</code> benchmark; <code>~7–9 ms</code> live CPU; <code>6.75 ms</code> solo on BANKNIFTY)—matching or beating discrete GPU FP32 latency with <b>zero GPU hardware dependency</b> while preserving high Fold-5 probability parity (Pearson <b>r = {d['parity_r_nf']:.4f}</b> on NIFTY 50, <b>r = {d['parity_r_bn']:.4f}</b> on BANKNIFTY) and achieving <b>55.00% Fold-5 accuracy</b>.</p>
</div>

<div class="fig-box">
  <img src="{fig_onnx}" alt="ONNX Latency vs Size Pareto Frontier">
  <div class="fig-cap"><b>Figure 7.5:</b> Single-sample (B=1) Latency vs. Artifact Size Pareto Frontier across NIFTY 50 (left) and BANKNIFTY (right). ONNX Dynamic INT8 dominates the optimal bottom-left corner (6.11 MiB, 6.75–12.55 ms on standard CPU).</div>
</div>

<div class="fig-box">
  <img src="{fig_parity}" alt="ONNX INT8 vs PyTorch FP32 Probability Parity">
  <div class="fig-cap"><b>Figure 7.6:</b> Fold-5 out-of-sample probability parity between PyTorch FP32 CPU and ONNX Dynamic INT8 CPU confirming tight calibration preservation (NIFTY 50 Pearson r = {d['parity_r_nf']:.4f}; BANKNIFTY Pearson r = {d['parity_r_bn']:.4f}).</div>
</div>

<h2>7.5 Limitations (Stated Honestly)</h2>
<ol>
  <li><b>Inherent Noise in 1-Day Equity Index Returns:</b> Daily closing-to-closing index direction is near-efficient, capping strictly leak-free 1-day ROC-AUC at <code>0.5239</code>. Actionable options alpha concentrates on multi-day trend regimes (<code>95.14%</code>) and 5-day significant breakouts (<code>55.92%</code>).</li>
  <li><b>Finite 2.8-Year OOF Horizon for Portfolio Significance:</b> While 700 OOF sessions provide strong statistical power for classification and Brier calibration tests (<code>p &lt; 0.005</code>), circular block-bootstrap confidence intervals on portfolio Sharpe and CAGR differences remain wide (<code>ns</code>)—consistent with Lo (2002), which shows 7–10+ years of live history are typically required for Sharpe-difference significance.</li>
  <li><b>Daily End-of-Day Bhavcopy Granularity &amp; Cross-Index Calibration:</b> Execution marks rely on daily NSE bhavcopy closing quotes (stressed up to 35 bps/side slippage) rather than tick-level limit-order-book snapshots. Furthermore, frozen-rule BANKNIFTY validation honestly showed that unretuned bearish short-spread triggers lost <code>-5.49%</code> during BANKNIFTY's +31.95% bull run, demonstrating that directional spread thresholds require asset-specific volatility calibration even though trend regimes, VIX drawdown throttling (<code>-39.91 pp</code> DD cut), options SHAP drivers, and ONNX compression transfer cleanly.</li>
  <li><b>Historical Paper Simulation vs. Live Brokerage Order Routing:</b> OptionEdge is an academic research prototype; live market mode fetches real-time Yahoo Finance history and accepts live option-chain overrides for scoring, but does not execute automated live brokerage orders, statutory Indian STT/stamp-duty accounting, or NSE lot-size rounding.</li>
</ol>

<!-- ======================== SECTION 8 (DEDICATED PAGE) ======================== -->
<div class="page-break"></div>
<h1><span class="sec-idx">8.</span>Final Deliverables, Repository and Demo</h1>

<h2>8.1 Project Links &amp; Verification Artifacts</h2>
<table class="doc-tbl">
  <thead>
    <tr><th style="width:30%;">Artifact / Resource</th><th>Verified Reference / Link</th></tr>
  </thead>
  <tbody>
    <tr><td><b>GitHub Source Code Repository</b></td><td><code>{_esc(META['github_url'])}</code></td></tr>
    <tr><td><b>Final Demo Video &amp; Assets</b></td><td><a href="{_esc(META['demo_url'])}">{_esc(META['demo_url'])}</a></td></tr>
    <tr><td><b>Automated Verification Suite</b></td><td><code>verify_all.py</code> &amp; <code>tests/test_pipeline.py</code> — <b>FINAL STATUS: PASS</b> (61/61 files, 7/7 SQLite tables, live ONNX sanity, <b>15/15 pytest passing</b>)</td></tr>
    <tr><td><b>Technical Reports &amp; Paper Assets</b></td><td><code>OptionEdge_Complete_Project_Guide.pdf</code>, <code>OptionEdge_IEEE_Research_Paper.pdf</code>, <code>paper_assets/figures/</code> (300-DPI PNG/PDF), <code>paper_assets/tables/</code> (LaTeX)</td></tr>
  </tbody>
</table>

<h2>8.2 Company Deliverables Compliance Checklist</h2>
<table class="doc-tbl compact">
  <thead>
    <tr><th style="width:48%;">Company Deliverable</th><th style="width:36%;">Repository Artifact / Evidence</th><th style="width:16%;text-align:center;">Status</th></tr>
  </thead>
  <tbody>
    <tr><td>Local 5-Year NSE Black-76 Options &amp; Greeks Engine (Dual Index)</td><td><code>data/banknifty_chain_builder.py</code>, <code>data/processed/</code></td><td style="text-align:center;"><span class="status-pill">Delivered</span></td></tr>
    <tr><td>Zero-Leakage 55-Feature Dataset &amp; 30-Bar Chart Pipeline</td><td><code>features/dataset.parquet</code>, <code>charts/w30_plain/</code></td><td style="text-align:center;"><span class="status-pill">Delivered</span></td></tr>
    <tr><td>5-Fold Purged Walk-Forward v4 Simplex Late-Fusion Models</td><td><code>ensemble/fusion_v3.py</code>, <code>models/checkpoints/</code></td><td style="text-align:center;"><span class="status-pill">Delivered</span></td></tr>
    <tr><td>Controlled Leakage Audit &amp; Formal Statistical Test Suite</td><td><code>models/leakage_audit.py</code>, <code>results/statistical_tests.csv</code></td><td style="text-align:center;"><span class="status-pill">Delivered</span></td></tr>
    <tr><td>Dual Explainability (Exact Native TreeSHAP + ViT CLS Attention)</td><td><code>models/explainability.py</code>, <code>results/fold5_shap_values.parquet</code></td><td style="text-align:center;"><span class="status-pill">Delivered</span></td></tr>
    <tr><td>Real 15–35 DTE NSE Vertical Spread Engine + VIX/HWM Throttle</td><td><code>backtest/engine.py</code>, <code>results/real_option_trades_volscaled.csv</code></td><td style="text-align:center;"><span class="status-pill">Delivered</span></td></tr>
    <tr><td>30-Point Stress Grid, Named Crash Audits &amp; BANKNIFTY Transfer</td><td><code>results/stress_test_grid.csv</code>, <code>results/cross_index_summary.csv</code></td><td style="text-align:center;"><span class="status-pill">Delivered</span></td></tr>
    <tr><td>ONNX FP32/FP16/INT8 Edge Artifacts (6.11 MiB) &amp; Benchmarks</td><td><code>inference_opt/artifacts/</code>, <code>results/inference_benchmark.csv</code></td><td style="text-align:center;"><span class="status-pill">Delivered</span></td></tr>
    <tr><td>Interactive 5-Tab Dual-Index Streamlit Terminal &amp; Live Mode</td><td><code>app.py</code>, <code>inference_opt/live_session.py</code>, <code>option_edge.db</code></td><td style="text-align:center;"><span class="status-pill">Delivered</span></td></tr>
    <tr><td>One-Command Audit Script &amp; 15/15 Automated Pytest Suite</td><td><code>verify_all.py</code>, <code>tests/test_pipeline.py</code></td><td style="text-align:center;"><span class="status-pill">Delivered</span></td></tr>
  </tbody>
</table>

<h2>8.3 Conclusion</h2>
<p>OptionEdge fulfills every technical and scientific objective agreed upon with <b>{_esc(META['company'])}</b> under the guidance of <b>{_esc(META['guide'])}</b> and <b>{_esc(META['mentor_name'])}</b>. By combining independent Black-76 put-call parity options pricing (including the repair of an upstream BANKNIFTY 0.0% liquidity defect), strict zero-leakage purged walk-forward validation across 700 unseen sessions, four-modality v4 Simplex Late Fusion, dual exact TreeSHAP and ViT attention explainability, risk-managed 15–35 DTE NSE vertical debit spreads (+55.83% return, 0.87 Sharpe, -15.26% Max DD across a 30-point stress plateau), honest frozen-rule cross-index validation on BANKNIFTY, and 6.11 MiB ONNX Dynamic INT8 CPU deployment verified by 15/15 automated causality tests, the project establishes a complete, transparent, and reproducible blueprint for modern multi-modal quantitative derivatives research.</p>

<!-- ======================== SECTION 9 (DEDICATED PAGE) ======================== -->
<div class="page-break"></div>
<h1><span class="sec-idx">9.</span>Final Submission to the Company (Email Proof &amp; Walkthrough Status)</h1>

<p>Upon completing all pre-final acceptance checks (frozen-rule BANKNIFTY generalization, ONNX INT8 quantization, and 15/15 automated causality tests), Group <b>{_esc(META['group_no'])}</b> scheduled the final live walkthrough and transmitted the complete verification and demo package to <b>{_esc(META['company'])}</b>.</p>

<table class="doc-tbl">
  <thead>
    <tr><th style="width:28%;">Submission Detail</th><th>Verified Record</th></tr>
  </thead>
  <tbody>
    <tr><td><b>Scheduled Walkthrough</b></td><td><b>04-12-2026, 5:00 PM – 5:30 PM IST</b> (Google Meet)</td></tr>
    <tr><td><b>Submission Email Sent</b></td><td><b>04-12-2026, 5:42 PM IST</b></td></tr>
    <tr><td><b>Sent To</b></td><td><b>{_esc(META['company'])}</b> — {_esc(META['mentor_name'])} (<code>{_esc(META['mentor_email'])}</code>)</td></tr>
    <tr><td><b>Walkthrough &amp; Sign-Off Status</b></td><td>The synchronous Google Meet walkthrough could not convene due to a mentor scheduling conflict. Accordingly, the complete verification package—including the repository link, Google Drive recorded demo walkthrough, <code>verify_all.py</code> 15/15 pass output, and live terminal screenshots—was submitted asynchronously via email at 5:42 PM IST for final industry sign-off.</td></tr>
  </tbody>
</table>

{ph_cal_invite}
{ph_final_email}

<!-- ======================== SECTION 10 (FINAL DEDICATED PAGE) ======================== -->
<div class="page-break"></div>
<h1><span class="sec-idx">10.</span>Completion Letter</h1>
<p>The official sponsored project completion letter issued by <b>{_esc(META['company'])}</b> confirming delivery and review of <b>OptionEdge</b> by Group <b>{_esc(META['group_no'])}</b> is attached below.</p>
{ph_completion}

</body>
</html>
"""


def generate_pdf(out_pdf: Path = OUT_PDF) -> Path:
    browser = _find_browser()
    html_text = build_html()

    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = Path(tmpdir) / "option_edge_proof_of_work.html"
        html_path.write_text(html_text, encoding="utf-8")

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
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if proc.returncode != 0 or not out_pdf.exists():
            raise RuntimeError(f"Chromium PDF compilation failed:\n{proc.stderr}")

    size_kb = out_pdf.stat().st_size / 1024.0
    print(f"Generated Proof of Work PDF: {out_pdf} ({size_kb:.1f} KiB)")
    return out_pdf


if __name__ == "__main__":
    generate_pdf()
