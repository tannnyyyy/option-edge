"""Render an authentic IEEE two-column conference PDF preview of OptionEdge_IEEE_Paper.tex via headless Chrome."""
from __future__ import annotations

import base64
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "paper_assets" / "figures"
OUT_PDF = ROOT / "OptionEdge_IEEE_Research_Paper.pdf"


def _find_browser() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    raise FileNotFoundError("No Chromium/Edge executable found.")


def _b64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def build_html() -> str:
    f0 = _b64(FIG_DIR / "fig0_architecture.png")
    f1 = _b64(FIG_DIR / "fig1_iv_smile_cross_index.png")
    f2 = _b64(FIG_DIR / "fig2_walk_forward_leakage.png")
    f3 = _b64(FIG_DIR / "fig3_modality_weights_and_shap.png")
    f4 = _b64(FIG_DIR / "fig4_trend_and_ablation.png")
    f5 = _b64(FIG_DIR / "fig5_equity_drawdown_crash.png")
    f6 = _b64(FIG_DIR / "fig6_stress_plateau_heatmap.png")
    f7 = _b64(FIG_DIR / "fig7_onnx_pareto_frontier.png")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>OptionEdge — IEEE Research Paper</title>
<style>
  @page {{
    size: letter;
    margin: 0.58in 0.56in 0.62in 0.56in;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 9.4pt;
    line-height: 1.21;
    color: #000000;
    margin: 0;
    padding: 0;
    text-align: justify;
    hyphens: auto;
  }}
  /* IEEE Title & Authors (Full Width) */
  .paper-title {{
    font-size: 20pt;
    font-weight: 700;
    text-align: center;
    line-height: 1.16;
    margin: 0 0 14pt 0;
  }}
  .author-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10pt 12pt;
    text-align: center;
    margin: 0 0 16pt 0;
    font-size: 9.2pt;
    line-height: 1.25;
  }}
  .author-name {{ font-size: 10pt; font-weight: 400; }}
  .author-aff {{ font-style: italic; }}
  .author-mail {{ font-family: "Courier New", monospace; font-size: 8.2pt; }}

  /* Two-Column IEEE Body */
  .ieee-body {{
    column-count: 2;
    column-gap: 0.24in;
  }}
  .abstract-block {{
    font-size: 8.9pt;
    font-weight: 700;
    line-height: 1.22;
    margin-bottom: 8pt;
  }}
  .abstract-label {{ font-style: italic; }}
  .keywords-block {{
    font-size: 8.9pt;
    font-weight: 700;
    line-height: 1.22;
    margin-bottom: 11pt;
  }}
  .keywords-label {{ font-style: italic; }}

  h1 {{
    font-size: 10pt;
    font-weight: 400;
    text-align: center;
    text-transform: uppercase;
    letter-spacing: 0.3px;
    margin: 11pt 0 5pt 0;
    break-after: avoid;
  }}
  h2 {{
    font-size: 9.6pt;
    font-weight: 400;
    font-style: italic;
    text-align: left;
    margin: 8pt 0 3pt 0;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 5pt 0;
    text-indent: 1em;
  }}
  p.noindent {{ text-indent: 0; }}
  ul, ol {{
    margin: 3pt 0 6pt 0;
    padding-left: 15pt;
  }}
  li {{ margin-bottom: 2.5pt; }}
  code {{
    font-family: "Courier New", Consolas, monospace;
    font-size: 8.1pt;
  }}

  /* Equations */
  .eq-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 5pt 0 6pt 0;
    font-style: italic;
    break-inside: avoid;
  }}
  .eq-math {{
    flex: 1;
    text-align: center;
    font-size: 9.2pt;
  }}
  .eq-num {{
    width: 24pt;
    text-align: right;
    font-style: normal;
    font-size: 9.2pt;
  }}

  /* Full-width spanning figures and tables */
  .span-all {{
    column-span: all;
    margin: 6pt 0 7pt 0;
    break-inside: avoid;
  }}
  .fig-box {{
    text-align: center;
    margin: 4pt 0 6pt 0;
    break-inside: avoid;
  }}
  .fig-box img {{
    max-width: 100%;
    max-height: 2.38in;
    width: auto;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  .fig-cap {{
    font-size: 8.2pt;
    line-height: 1.22;
    text-align: left;
    margin-top: 3.5pt;
  }}

  /* IEEE Tables */
  .tbl-wrap {{
    margin: 6pt 0 8pt 0;
    break-inside: avoid;
  }}
  .tbl-cap {{
    font-size: 8.2pt;
    text-align: center;
    text-transform: uppercase;
    margin-bottom: 3.5pt;
    line-height: 1.2;
  }}
  table.ieee-tbl {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.5pt;
    line-height: 1.18;
    text-align: left;
  }}
  table.ieee-tbl.compact {{ font-size: 7.0pt; }}
  table.ieee-tbl thead th {{
    border-top: 1.1pt solid #000;
    border-bottom: 0.7pt solid #000;
    padding: 2.5pt 3pt;
    font-weight: 700;
  }}
  table.ieee-tbl tbody td {{
    padding: 2pt 3pt;
  }}
  table.ieee-tbl tbody tr:last-child td {{
    border-bottom: 1.1pt solid #000;
  }}
  table.ieee-tbl tr.mid-rule td {{
    border-top: 0.5pt solid #666;
  }}
  table.ieee-tbl .num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}
  table.ieee-tbl tr.bold-row td {{ font-weight: 700; }}

  /* References */
  .refs {{
    font-size: 8.0pt;
    line-height: 1.2;
    text-align: left;
  }}
  .refs p {{
    text-indent: -16pt;
    padding-left: 16pt;
    margin-bottom: 2.8pt;
  }}
</style>
</head>
<body>

<div class="paper-title">OptionEdge: Zero-Leakage Multi-Modal Vision Transformer and Black-76 Options Microstructure Fusion with ONNX INT8 Optimization for Indian Index Derivatives</div>

<div class="author-grid">
  <div>
    <div class="author-name">Gopal Upadhye</div>
    <div class="author-aff">Dept. of AI &amp; DS</div>
    <div>Vishwakarma Institute of Technology</div>
    <div>Pune, India</div>
    <div class="author-mail">gopal.upadhye@vit.edu</div>
  </div>
  <div>
    <div class="author-name">Tanay Agrawal</div>
    <div class="author-aff">Dept. of AI &amp; DS</div>
    <div>Vishwakarma Institute of Technology</div>
    <div>Pune, India</div>
    <div class="author-mail">tanay.agrawal241@vit.edu</div>
  </div>
  <div>
    <div class="author-name">Mohit Agrawal</div>
    <div class="author-aff">Dept. of AI &amp; DS</div>
    <div>Vishwakarma Institute of Technology</div>
    <div>Pune, India</div>
    <div class="author-mail">mohit.agrawal24@vit.edu</div>
  </div>
  <div>
    <div class="author-name">Ayush Bagde</div>
    <div class="author-aff">Dept. of AI &amp; DS</div>
    <div>Vishwakarma Institute of Technology</div>
    <div>Pune, India</div>
    <div class="author-mail">ayush.bagde24@vit.edu</div>
  </div>
  <div>
    <div class="author-name">Vibhav Bagade</div>
    <div class="author-aff">Dept. of AI &amp; DS</div>
    <div>Vishwakarma Institute of Technology</div>
    <div>Pune, India</div>
    <div class="author-mail">vibhav.bagade24@vit.edu</div>
  </div>
  <div>
    <div class="author-name">Shreyash Bhandare</div>
    <div class="author-aff">Dept. of AI &amp; DS</div>
    <div>Vishwakarma Institute of Technology</div>
    <div>Pune, India</div>
    <div class="author-mail">shreyash.bhandare24@vit.edu</div>
  </div>
</div>

<div class="ieee-body">

<div class="abstract-block">
  <span class="abstract-label">Abstract—</span>Equity index options markets such as India's NIFTY 50 and BANKNIFTY embed rich forward-looking expectations inside implied volatility skew, dealer gamma positioning, and open-interest dynamics that unimodal candlestick classifiers ignore. Conversely, recent Vision Transformer (ViT) financial charting papers reporting 90%–96% directional accuracy frequently suffer from overlapping-window look-ahead leakage, frictionless spot-flipping backtests, and unoptimized GPU-bound inference. This paper presents OptionEdge, a strictly causal, zero-leakage multi-modal options analytics framework uniting four complementary modalities: (1) frozen <code>vit_tiny_patch16_224</code> and Histogram of Oriented Gradients (HOG) visual features extracted from 30-bar candlestick charts, (2) Black-76 put-call parity implied volatility and Greeks microstructure, (3) price technicals, and (4) strictly lagged global macroeconomic lead-lag indicators. Evaluated across five expanding purged walk-forward folds covering 700 strictly unseen out-of-sample sessions (2024–2026) on both NIFTY 50 and BANKNIFTY, OptionEdge achieves 95.14% weekly trend regime accuracy (0.9821 ROC-AUC; Exact McNemar <i>p</i>=0.0043, Diebold-Mariano <i>p</i>=1.35×10<sup>−6</sup> vs. persistence) and 0.5143 reversal-trigger F1. Routing causal signals into actual historical 15–35 days-to-expiry (DTE) NSE vertical debit spreads with VIX-targeted sizing and a causal high-water-mark drawdown throttle delivers +55.83% total return (0.8735 Sharpe, 1.1345 Calmar, −15.26% max drawdown) versus +17.42% for NIFTY 50 Buy &amp; Hold, while remaining profitable across a 30-point sleeve-and-slippage stress plateau. Finally, ONNX Dynamic INT8 quantization compresses the end-to-end neural model 3.47× (21.16 → 6.11 MiB) and accelerates CPU inference 2.43–2.52× (6.75–12.55 ms), deployed inside an interactive dual-index quant terminal with dual TreeSHAP and ViT attention explainability.
</div>

<div class="keywords-block">
  <span class="keywords-label">Index Terms—</span>Multi-Modal Deep Learning, Vision Transformer (ViT), Black-76 Option Pricing, Purged Walk-Forward Validation, Options Microstructure, Late-Fusion Simplex Stacking, TreeSHAP Explainability, ONNX INT8 Quantization, Algorithmic Risk Control, NIFTY 50, BANKNIFTY.
</div>

<h1>I. Introduction</h1>
<p class="noindent">India's National Stock Exchange (NSE) operates the world's largest equity index derivatives marketplace by contract volume, led by the flagship NIFTY 50 and BANKNIFTY index options chains. Unlike raw open-high-low-close (OHLC) spot price bars, liquid options chains encode market-implied expectations of future volatility, tail-risk asymmetry, and dealer hedging flows through put-call implied volatility (IV) skew, term structure slope, put-call open-interest ratios, and aggregate gamma exposure [1]–[3]. Despite this rich microstructure, most machine learning forecasting studies remain unimodal, relying exclusively on either lagged price indicators or image-converted candlestick charts.</p>

<p>Recently, computer-vision architectures—including Convolutional Neural Networks (CNNs) and Vision Transformers (ViTs) [5]—have been applied to 2D candlestick images, with several studies reporting 90%–96% directional accuracy [7], [8]. However, translating such prototypes into reliable financial decision-support systems exposes three critical methodological and engineering gaps:</p>
<ol>
  <li><b>Overlapping-Window Data Leakage:</b> Randomly shuffling sliding 30-day candlestick charts across training and test sets leaks 29 of 30 identical daily bars into the training split, inflating out-of-sample scores far beyond economically plausible levels [11]. Furthermore, joining same-day U.S. macroeconomic closes onto Indian market dates introduces subtle overnight look-ahead bias because U.S. exchanges settle hours after NSE closes at 15:30 IST.</li>
  <li><b>Naive Execution Assumptions:</b> Evaluating classifiers on zero-friction daily spot flips ignores option theta decay, wide bid-ask slippage, turnover drag, and market crash drawdowns.</li>
  <li><b>Opaque, Heavyweight Inference:</b> Deploying full FP32 Vision Transformers requires discrete GPU infrastructure, offers no mathematical attribution for risk committees, and lacks automated causality verification.</li>
</ol>

<p>To address all three challenges end-to-end, this paper introduces <b>OptionEdge</b>, a strictly causal, zero-leakage multi-modal options analytics and edge deployment system making five concrete contributions: (i) an independent Black-76 put-call parity engine that repairs a critical upstream 0.0% liquidity bug on BANKNIFTY; (ii) zero-leakage four-modality v4 simplex late fusion across five expanding purged walk-forward folds; (iii) exact native TreeSHAP (&lt;1.5×10<sup>−7</sup> additivity error), on-demand ViT attention overlays, and formal paired statistical tests; (iv) real historical 15–35 DTE NSE vertical spread execution with VIX-targeted drawdown control, a 30-point stress plateau, and frozen-rule BANKNIFTY cross-index transfer; and (v) ONNX Dynamic INT8 CPU compression (6.11 MiB, 6.75–12.55 ms) resolving a Turing TU117 FP16 latency regression inside an interactive 5-tab quant terminal verified by 15 automated <code>pytest</code> suites.</p>

<h1>II. Literature Review</h1>
<p class="noindent">Financial forecasting research has progressed from classical autoregressive models to deep representation learning across tabular and visual modalities.</p>

<h2>A. Computer Vision and Candlestick Representation Learning</h2>
<p class="noindent">Converting OHLC time series into 2D candlestick images allows vision models to capture multi-bar price geometry directly. Cohen et al. [9] and Jiang et al. [10] demonstrated that CNN-based chart representations extract predictive signals when evaluated strictly out of time. Dosovitskiy et al. [5] introduced Vision Transformers (ViTs), inspiring financial adaptations such as Sherasiya et al. [7] and Kpereobong et al. [8], the latter combining Histogram of Oriented Gradients (HOG) [6] with ViT embeddings. While HOG+ViT fusion captures complementary local edge orientation and global patch context, published benchmarks often rely on random train/test splits of sliding windows, violating temporal causality.</p>

<h2>B. Options Pricing and Implied Microstructure Information</h2>
<p class="noindent">Black's futures option pricing model (Black-76) [1] avoids the unobservable continuous dividend-yield assumption required by standard Black-Scholes by pricing options directly off the expiry forward price recovered via put-call parity. Empirical derivatives literature establishes that options-implied volatility skew [2], volatility risk premium, and net buying pressure reflected in open interest and dealer gamma [3], [4] carry incremental information regarding future equity returns and crash regimes.</p>

<h2>C. Temporal Leakage, Walk-Forward Validation, and Statistical Testing</h2>
<p class="noindent">López de Prado [11] formalized purged and embargoed cross-validation to prevent information leakage across overlapping return labels. Rigorous econometric evaluation combines Exact McNemar tests [16] for paired classification accuracy, Diebold-Mariano tests [17] with Newey-West HAC variance for proper scoring rules (Brier score), and circular block-bootstrapping [18] for portfolio metrics, recognizing Lo's [19] finite-sample variance bounds on Sharpe ratio estimation.</p>

<h2>D. Explainable AI and Quantized Edge Deployment</h2>
<p class="noindent">TreeSHAP [13] computes exact polynomial-time Shapley values satisfying local additivity for gradient-boosted trees [12], while ViT attention maps [14] localize visual focus. For deployment, ONNX Runtime dynamic INT8 quantization [20], [21] compresses transformer linear layers by ~3–4× and enables low-latency CPU inference without discrete GPUs. OptionEdge unifies all four threads into one zero-leakage platform.</p>

<h1>III. Methodology</h1>
<p class="noindent">OptionEdge integrates market data engineering, Black-76 option pricing, zero-leakage multi-modal learning, exact explainability, risk-managed derivatives execution, and quantized edge deployment inside one unified framework.</p>

<h2>A. System Architecture</h2>
<p class="noindent">Fig. 1 depicts the end-to-end architecture of OptionEdge. Raw historical NSE F&amp;O bhavcopy files, spot indices, India VIX, and global macro feeds pass through a strictly causal preprocessing pipeline into four modality-specific feature branches. Five expanding purged walk-forward folds generate strictly out-of-sample probabilities via v4 simplex late fusion, simultaneously driving dual explainability, formal paired statistical audits, real 15–35 DTE NSE vertical spread execution, and a 6.11 MiB ONNX INT8 CPU deployment powering a 5-tab dual-index Streamlit terminal.</p>

<div class="span-all">
  <div class="fig-box">
    <img src="{f0}" alt="OptionEdge System Architecture">
    <div class="fig-cap"><b>Fig. 1.</b> Overall Architecture of the OptionEdge System: end-to-end strictly causal pipeline from raw NSE F&amp;O bhavcopy and Black-76 parity pricing through four-modality purged walk-forward late fusion, ONNX INT8 edge quantization, dual explainability, real NSE vertical spread execution, and interactive dual-index live terminal.</div>
  </div>
</div>

<h2>B. Black-76 Put-Call Parity Forward and Greeks Engine</h2>
<p class="noindent">Rather than applying naive Black-Scholes with an assumed dividend yield, OptionEdge models European index options via Black-76 [1]. For every trading date <i>t</i> and expiry <i>T</i>, we isolate liquid near-ATM call-put pairs (|<i>K</i>/<i>S<sub>t</sub></i> − 1| ≤ 10%, traded contracts &gt; 0) and recover the model-free expiry forward price <i>F<sub>t,T</sub></i> by median put-call parity:</p>
<div class="eq-row">
  <div class="eq-math">F<sub>t,T</sub> = median<sub>K</sub>( K + e<sup>r&tau;</sup> (C(K) &minus; P(K)) ), &nbsp;&nbsp; r = 6.5%</div>
  <div class="eq-num">(1)</div>
</div>
<p class="noindent">where &tau; = DTE/365 is annualized time to expiry and <i>r</i> = 6.5% reflects the Indian RBI T-Bill benchmark. Given <i>F<sub>t,T</sub></i>, the Black-76 fair value for a call (&omega; = +1) or put (&omega; = −1) is:</p>
<div class="eq-row">
  <div class="eq-math">V<sub>&omega;</sub>(F, K, &tau;, &sigma;) = e<sup>&minus;r&tau;</sup> &omega; [ F &Phi;(&omega; d<sub>1</sub>) &minus; K &Phi;(&omega; d<sub>2</sub>) ]</div>
  <div class="eq-num">(2)</div>
</div>
<p class="noindent">where <i>d</i><sub>1,2</sub> = [ln(<i>F</i>/<i>K</i>) ± &frac12;&sigma;<sup>2</sup>&tau;] / (&sigma;&radic;&tau;). Because Newton-Raphson diverges on deep OTM contracts where vega vanishes, we invert (2) via vectorized 64-step bisection over &sigma; &isin; [10<sup>−4</sup>, 5.0]:</p>
<div class="eq-row">
  <div class="eq-math">| V<sub>&omega;</sub>(F, K, &tau;, &sigma;&#770;) &minus; V<sub>&omega;</sub><sup>mkt</sup> | &lt; 10<sup>&minus;10</sup></div>
  <div class="eq-num">(3)</div>
</div>
<p class="noindent">From &sigma;&#770;, analytical spot-adjusted Greeks (<code>delta_s</code>, <code>gamma_s</code>, <code>vega</code>, <code>theta</code>, <code>rho</code>, <code>vanna</code>, <code>vomma</code>) are computed. Only genuinely traded contracts (<code>contracts&gt;0</code>, <code>oi&gt;0</code>, <code>price&ge;0.05</code>, solved IV, <code>fwd_source=="parity"</code>, DTE ≤ 400) enter downstream features.</p>

<h2>C. Zero-Leakage Four-Modality Feature Engineering</h2>
<p class="noindent">From 1,228 aligned daily NSE sessions (2021-12-03 to 2026-12-02; 0.000% nulls), enforcing a 30-bar visual warmup and reserving 5 forward rows yields <b>1,190 aligned trading days</b> (2022-01-19 to 2026-11-25) across identical dates for both NIFTY 50 and BANKNIFTY. All 55 features at date <i>t</i> use strictly data settled at or before 15:30 IST on day <i>t</i>:</p>
<ul>
  <li><b>Modality 1 — Price &amp; Technicals (17 feat.; 6 core):</b> 1d/3d/5d/10d returns, <code>gap_open</code>, intraday range, candle body, Wilder <code>rsi_14</code>, MACD histogram, <code>ema_10/20_ratio</code>, <code>sma_20_ratio</code>, Bollinger position, <code>atr_14_pct</code>, and 10d/20d realized volatility.</li>
  <li><b>Modality 2 — Black-76 Microstructure (18 feat.; 9 core):</b> ATM IV, OTM put/call IV, put-call <code>iv_skew</code>, <code>iv_term_structure</code>, <code>iv_rv_spread</code>, 1d ATM IV change, <code>pcr_oi</code> and z-score, net OI change ratio, ATM call delta, ATM gamma, <code>gamma_oi_imbalance</code>, vega, theta, and vanna.</li>
  <li><b>Modality 3 — Global Macro &amp; Peer Lead-Lag (14 feat.):</b> All six non-Indian tickers (<code>^GSPC</code>, <code>^IXIC</code>, <code>^VIX</code>, <code>INR=X</code>, <code>BZ=F</code>, <code>^TNX</code>) close <i>after</i> NSE 15:30 IST and are strictly lagged by one NSE trading day (<code>shift(1)</code>). Same-day peer relative strength (<code>bn_nifty_rs_5d</code> / <code>nifty_bn_rs_5d</code>) settles simultaneously at 15:30 IST.</li>
  <li><b>Modality 4 — Visual Candlestick Branch (ViT + HOG):</b> Causal [<i>t</i>−29..<i>t</i>] 30-bar dark plain 224×224 RGB OHLC charts feed frozen <code>vit_tiny_patch16_224</code> (192-d → fold-fit PCA-12) and Dalal-Triggs HOG (64×64, 8×8 cells, 9 bins, 2×2 L2-Hys = 1,764-d → fold-fit PCA-8).</li>
</ul>

<h2>D. Expanding Purged Walk-Forward Validation Protocol</h2>
<p class="noindent">All models are evaluated across <i>K</i>=5 expanding chronological folds yielding 5 × 140 = <b>700 unseen OOF sessions</b> (2024-01-16 to 2026-11-25). For each fold <i>k</i> with fit indices <i>F<sub>k</sub></i>, validation slice <i>V<sub>k</sub></i>, test slice <i>T<sub>k</sub></i>, and purge gap <i>g</i> &isin; &#123;1, 5&#125;:</p>
<div class="eq-row">
  <div class="eq-math">max(F<sub>k</sub>) &lt; min(V<sub>k</sub>), &nbsp;&nbsp;&nbsp; max(V<sub>k</sub>) + g &lt; min(T<sub>k</sub>)</div>
  <div class="eq-num">(4)</div>
</div>
<p class="noindent">Every scaler, PCA projection, label denoising filter (|<i>r</i><sub><i>t</i>+1</sub>| ≥ 0.20% on <i>F<sub>k</sub></i> only), Platt slope, and simplex weight fits strictly inside <i>F<sub>k</sub></i> &cup; <i>V<sub>k</sub></i>.</p>

<h2>E. Multi-Task Formulation and v4 Simplex Late Fusion</h2>
<p class="noindent">We define three targets: <b>Task A</b> next-day direction (<i>g</i>=1), <b>Task B</b> weekly options trend regime (EMA<sub>5</sub>(<i>t</i>+1) &gt; EMA<sub>15</sub>(<i>t</i>+1), <i>g</i>=1), and <b>Task C</b> 5-day significant breakouts (|<i>r</i><sub>5d</sub>| ≥ 1%, <i>g</i>=5). In v4 Late-Fusion Simplex Stacking, we train four regularized domain experts (Price, Options, Macro, and ONNX-exportable neural net <code>OptionEdgeV3Net</code> = Frozen ViT + Top-20 tabular), apply monotonic Platt calibration [15] on <i>V<sub>k</sub></i>, and solve for convex simplex weights <b>w</b><sub><i>k</i></sub> strictly on <i>V<sub>k</sub></i>:</p>
<div class="eq-row">
  <div class="eq-math">min<sub>w<sub>k</sub></sub> (1/|V<sub>k</sub>|) &Sigma;<sub>i&isin;V<sub>k</sub></sub> (&Sigma;<sub>m=1</sub><sup>4</sup> w<sub>k,m</sub> p&#770;<sub>i</sub><sup>(m)</sup> &minus; y<sub>i</sub>)<sup>2</sup> + &lambda; ||w<sub>k</sub> &minus; &frac14;1||<sub>2</sub><sup>2</sup></div>
  <div class="eq-num">(5)</div>
</div>
<p class="noindent">subject to &Sigma;<sub><i>m</i>=1</sub><sup>4</sup> <i>w<sub>k,m</sub></i> = 1 and <i>w<sub>k,m</sub></i> ≥ 0.08, preventing modality collapse and nearly halving out-of-sample calibration error.</p>

<h2>F. Dual Explainability and Paired Statistical Rigor</h2>
<p class="noindent">Exact native XGBoost TreeSHAP [13] (<code>pred_contribs=True</code>) on all 140 Fold-5 days verifies mathematical Shapley additivity:</p>
<div class="eq-row">
  <div class="eq-math">max<sub>i&isin;T<sub>5</sub></sub> | &phi;<sub>i,0</sub> + &Sigma;<sub>j=1</sub><sup>d</sup> &phi;<sub>i,j</sub> &minus; f<sub>margin</sub>(x<sub>i</sub>) | &lt; 10<sup>&minus;4</sup></div>
  <div class="eq-num">(6)</div>
</div>
<p class="noindent">On-demand last-block multi-head ViT CLS self-attention overlays explain visual focus. All 700-day claims are tested via Exact McNemar [16], Newey-West lag-1 Diebold-Mariano [17], and 5,000-resample Circular Block-Bootstrap (<i>L</i>=5) [18].</p>

<h2>G. Volatility-Scaled Real NSE Vertical Spread Execution</h2>
<p class="noindent">Causal signals trade actual 2024–2026 liquid 15–35 DTE NSE vertical debit spreads (Bull Call: long ATM CE + short ~2% OTM CE; Bear Put: long ATM PE + short ~2% OTM PE), rolling at DTE ≤ 4 with 15 bps/side slippage and 6.5% p.a. RBI T-Bill collateral yield. Entry sleeve <i>s<sub>t</sub></i> uses strictly backward-looking India VIX and a causal high-water-mark throttle <i>m<sub>t</sub></i>:</p>
<div class="eq-row">
  <div class="eq-math">s<sub>t</sub><sup>base</sup> = clip(0.06 &times; (14.0 / VIX<sub>t</sub>), 0.03, 0.075), &nbsp;&nbsp; s<sub>t</sub> = m<sub>t</sub> &middot; s<sub>t</sub><sup>base</sup></div>
  <div class="eq-num">(7)</div>
</div>
<div class="eq-row">
  <div class="eq-math">m<sub>t</sub> = 0.5 &nbsp;if DD<sub>t</sub> &le; &minus;10% (latched until DD<sub>t</sub> &gt; &minus;5%), &nbsp;else 1.0</div>
  <div class="eq-num">(8)</div>
</div>

<h2>H. ONNX FP16 and Dynamic INT8 Edge Quantization</h2>
<p class="noindent">Fold-5 <code>OptionEdgeV3Net</code> (with baked Platt calibration) exports to single-file ONNX FP32 (opset 17), mixed-precision ONNX FP16 (LayerNorm/Softmax kept in FP32 with topological sorting), and ONNX Dynamic INT8 (QInt8 MatMul/Gemm) for GPU-free CPU serving [21].</p>

<h1>IV. Implementation</h1>

<h2>A. Software Environment and Hardware Stack</h2>
<p class="noindent">OptionEdge is built in Python 3.14 using PyTorch (CUDA 12.x), <code>timm</code>, XGBoost, scikit-learn, SciPy, ONNX Runtime, SQLite, Plotly, and Streamlit 1.68 on a consumer laptop with an NVIDIA GeForce GTX 1650 (4 GB VRAM, Turing TU117 die) and standard x86-64 CPU.</p>

<h2>B. Data Pipeline and Upstream Bank Nifty Bug Repair</h2>
<p class="noindent">Auditing the upstream NSE options dataset revealed <b>0.0% liquid rows</b> on BANKNIFTY. Inspecting <code>virain/chain.py</code> (line 107) revealed hardcoded <code>spot_mod.load("NIFTY")</code> joining NIFTY spot (~23,743) onto BANKNIFTY strikes (~51,439), causing <i>K</i>/<i>S</i> ≈ 2.16 to fail the ±10% parity band on 100% of expiries and distorting spot deltas to +2.08. Our isolated builder (<code>data/banknifty_chain_builder.py</code>) fixed the join with authentic <code>^NSEBANK</code> OHLC, restoring <b>41.50% liquidity</b> (637,632 / 1,536,610 contract-days), <b>2.32 bp</b> median forward parity error (+0.00 bp bias), 2.09×10<sup>−11</sup> max re-pricing error, and <i>r</i> = 0.9359 ATM 30d IV–VIX correlation (stable across SEBI's Nov 2024 weekly-expiry discontinuation: 41.0% pre vs. 42.7% post). Fig. 2 confirms consistent equity-index negative skew on both indices.</p>

<div class="span-all">
  <div class="fig-box">
    <img src="{f1}" alt="Cross-Index IV Smile Validation">
    <div class="fig-cap"><b>Fig. 2.</b> Independent Black-76 implied volatility smile validation across NIFTY 50 (left) and repaired BANKNIFTY (right) 20–40 DTE liquid OTM chains. Both indices exhibit textbook negative skew, sub-2.5 bp forward parity agreement with monthly futures, and &gt;0.93 correlation with India VIX.</div>
  </div>
</div>

<h2>C. Strict File Isolation and Automated Causality Verification</h2>
<p class="noindent">All BANKNIFTY artifacts are strictly namespaced (<code>banknifty_*</code>) without modifying any NIFTY 50 file. A one-command verifier (<code>verify_all.py</code>) validates 61 required files, 7 SQLite tables, live ONNX INT8 sanity on both indices, and <b>15 automated <code>pytest</code> suites</b>—including mathematical future-perturbation tests proving that scrambling all future returns, signals, and India VIX after day <i>t</i> leaves positions and equity on days 0..<i>t</i> bit-for-bit identical.</p>

<h2>D. Interactive 5-Tab Dual-Index Quant Terminal and Live Mode</h2>
<p class="noindent"><code>app.py</code> delivers a minimalist dark institutional Streamlit terminal with a global <code>NIFTY 50 | BANKNIFTY</code> switcher and <code>@st.fragment</code> instant reruns: <b>Tab 1</b> (Historical OOF Replay + Live Yahoo Market Session in ~9.2 ms + ViT Attention + TreeSHAP + 5-slider What-If Simulator), <b>Tab 2</b> (Multi-Task, Simplex Weights, Top-10 SHAP, Cross-Index Table, Ablations &amp; Formal Stat Tests), <b>Tab 3</b> (Walk-Forward Gantt &amp; Regimes), <b>Tab 4</b> (Synchronized Equity/Drawdown, Trade #8 Proof, Clickable 70/72-Trade Payoff Inspector, Stress Heatmap &amp; Crash Audits), and <b>Tab 5</b> (ONNX Pareto Frontier, GTX 1650 Analysis &amp; Live 50-Iter Benchmark).</p>

<h1>V. Results and Discussion</h1>

<h2>A. Controlled Leakage Audit and Purged Walk-Forward Integrity</h2>
<p class="noindent">To demonstrate why published ViT candlestick studies report unrealistic 90%+ accuracy, Fig. 3b runs a controlled leakage audit on our exact NIFTY 50 features. Replacing our purged split (Fig. 3a) with a random 80/20 shuffle inflates 5-day Random Forest ROC-AUC from <b>0.5113 → 0.6149 (+10.4 pp)</b> and 1-day XGBoost from <b>0.489 → 0.592 (+10.3 pp)</b> purely through overlapping-window leakage.</p>

<div class="span-all">
  <div class="fig-box">
    <img src="{f2}" alt="Walk Forward Timeline and Leakage Audit">
    <div class="fig-cap"><b>Fig. 3.</b> (a) Expanding 5-fold purged walk-forward timeline (2022–2026; 700 strictly unseen OOF trading days). (b) Controlled Leakage Audit demonstrating that random 80/20 shuffling inflates identical features by +7.3 to +10.4 pp ROC-AUC through overlapping-window leakage.</div>
  </div>
</div>

<h2>B. Four-Modality Ablation and Multi-Task Performance</h2>
<p class="noindent">Table I reports 700-day OOF ablation on Task A (1-day direction). Early 43-feature concatenation (<code>hybrid_fusion_v3</code>) diluted signal (0.4995 AUC, 0.0857 ECE). By contrast, <code>option_edge_late_fusion_v4</code> learned balanced inner-validation simplex weights (28.1% ViT-Net, 25.5% Price, 24.0% Macro, 22.4% Options), lifting multi-modal AUC to <b>0.5239</b> (all 5/5 folds &gt; 0.50), cutting calibration error nearly in half (0.0464 ECE), and beating v3 on Brier score (Diebold-Mariano <i>p</i>=0.00077).</p>

<div class="tbl-wrap">
  <div class="tbl-cap">TABLE I. NIFTY 50 Four-Modality Ablation and v4 Simplex Late Fusion (700 OOF Days, Task A)</div>
  <table class="ieee-tbl compact">
    <thead>
      <tr><th>Model Configuration</th><th class="num">Acc</th><th class="num">F1</th><th class="num">MCC</th><th class="num">AUC</th><th class="num">Brier</th><th class="num">ECE</th></tr>
    </thead>
    <tbody>
      <tr><td><code>price_only_v3</code> (6f)</td><td class="num">0.5471</td><td class="num">0.6327</td><td class="num">+0.0896</td><td class="num">0.5548</td><td class="num">0.2486</td><td class="num">0.0237</td></tr>
      <tr><td><code>options_only_v3</code> (9f)</td><td class="num">0.4957</td><td class="num">0.4891</td><td class="num">-0.0068</td><td class="num">0.4958</td><td class="num">0.2559</td><td class="num">0.0576</td></tr>
      <tr><td><code>macro_only_v3</code> (14f)</td><td class="num">0.4857</td><td class="num">0.5714</td><td class="num">-0.0432</td><td class="num">0.5024</td><td class="num">0.2571</td><td class="num">0.0867</td></tr>
      <tr><td><code>visual_hog_vit_v3</code></td><td class="num">0.4586</td><td class="num">0.5280</td><td class="num">-0.0945</td><td class="num">0.4451</td><td class="num">0.2586</td><td class="num">0.0937</td></tr>
      <tr><td><code>option_edge_v3_net</code></td><td class="num">0.5214</td><td class="num">0.5900</td><td class="num">+0.0350</td><td class="num">0.5064</td><td class="num">0.2562</td><td class="num">0.0524</td></tr>
      <tr><td><code>hybrid_fusion_v3</code></td><td class="num">0.4871</td><td class="num">0.5403</td><td class="num">-0.0327</td><td class="num">0.4995</td><td class="num">0.2571</td><td class="num">0.0857</td></tr>
      <tr class="bold-row"><td><code>late_fusion_v4</code></td><td class="num">0.5086</td><td class="num">0.5855</td><td class="num">+0.0069</td><td class="num">0.5239</td><td class="num">0.2518</td><td class="num">0.0464</td></tr>
      <tr><td><code>master_signal_v4</code></td><td class="num">0.5129</td><td class="num">0.5566</td><td class="num">+0.0208</td><td class="num">0.5175</td><td class="num">0.2529</td><td class="num">0.0359</td></tr>
    </tbody>
  </table>
</div>

<p>On actionable horizons (Fig. 4), <b>Task B (Weekly Trend Regime)</b> reaches <b>95.14% accuracy, 0.9821 ROC-AUC, and 0.9010 MCC</b> on NIFTY 50—beating persistence (93.14%, 0.9302 AUC) by +2.00 pp (McNemar <i>p</i>=0.0043) while anticipating 37.5% (18/48) of turning-point reversals (<b>0.5143 Reversal Trigger F1</b> vs. 0.0000 for persistence). On <b>Task C (5-day breakouts, |<i>r</i><sub>5d</sub>| ≥ 1%)</b>, <code>swing_fusion_v3</code> achieves <b>55.92% accuracy</b> (0.5995 F1, +0.1095 MCC, 0.5493 AUC) across 397 events.</p>

<div class="span-all">
  <div class="fig-box">
    <img src="{f4}" alt="Weekly Trend AUC and Reversal Trigger F1">
    <div class="fig-cap"><b>Fig. 4.</b> Task B Weekly Trend Regime ROC-AUC (left) and Turning-Point Reversal Anticipation F1 (right) across NIFTY 50 and BANKNIFTY. Persistence scores 0.000 on reversals by definition, whereas OptionEdge anticipates transitions on both indices with Diebold-Mariano calibration significance <i>p</i> &lt; 0.001.</div>
  </div>
</div>

<h2>C. Dual Explainability and Paired Statistical Significance</h2>
<p class="noindent">Fig. 5 displays balanced fold simplex weights and exact Fold-5 TreeSHAP attributions (additivity error 1.453×10<sup>−7</sup> on NIFTY 50; 4.470×10<sup>−8</sup> on BANKNIFTY). All three tabular domains appear in NIFTY 50's Top-5 drivers (<code>gap_open</code>, <code>iv_skew</code>, <code>usdinr_ret_1d_lag1</code>, <code>pcr_oi</code>, <code>gamma_oi_imbalance</code>), while <b>4 of BANKNIFTY's Top-5 drivers</b> are Black-76 options microstructure features. Table II summarizes all 12 paired statistical tests: classification and Brier calibration gains are highly significant (<i>p</i>=0.0043 McNemar; <i>p</i>=1.35×10<sup>−6</sup> &amp; 0.00077 DM), while 2.8-year block-bootstrap intervals on portfolio Sharpe/CAGR are honestly reported as <code>ns</code> per Lo [19].</p>

<div class="span-all">
  <div class="fig-box">
    <img src="{f3}" alt="Simplex Weights and TreeSHAP">
    <div class="fig-cap"><b>Fig. 5.</b> (a) Balanced fold-by-fold simplex fusion weights learned strictly on internal validation slices. (b)–(c) Exact Fold-5 global Mean-|SHAP| feature importance on NIFTY 50 and BANKNIFTY showing consistent reliance on Black-76 options skew, PCR, and gamma exposure.</div>
  </div>
</div>

<div class="span-all">
  <div class="tbl-wrap">
    <div class="tbl-cap">TABLE II. Formal Paired Statistical Significance Suite on 700 Unseen NIFTY 50 OOF Sessions (2024–2026)</div>
    <table class="ieee-tbl">
      <thead>
        <tr><th>Statistical Test</th><th>Paired Comparison (A vs. B)</th><th>Metric</th><th class="num">Stat</th><th class="num">Diff</th><th class="num"><i>p</i>-value</th><th>Sig.</th></tr>
      </thead>
      <tbody>
        <tr><td>Exact McNemar</td><td><code>trend_fusion_v3</code> vs. <code>persistence_baseline</code></td><td>Accuracy Diff (A−B)</td><td class="num">7.682</td><td class="num">+0.0200</td><td class="num">0.00434</td><td><b>** p&lt;0.01</b></td></tr>
        <tr><td>Exact McNemar</td><td><code>trend_fusion_v3</code> vs. <code>majority_baseline</code></td><td>Accuracy Diff (A−B)</td><td class="num">240.214</td><td class="num">+0.3843</td><td class="num">1.51e-65</td><td><b>*** p&lt;0.001</b></td></tr>
        <tr><td>Exact McNemar</td><td><code>hybrid_fusion_v2</code> vs. <code>vit_only</code></td><td>Accuracy Diff (A−B)</td><td class="num">4.893</td><td class="num">+0.0586</td><td class="num">0.0268</td><td><b>* p&lt;0.05</b></td></tr>
        <tr><td>Exact McNemar</td><td><code>option_edge_late_fusion_v4</code> vs. <code>hybrid_fusion_v3</code></td><td>Accuracy Diff (A−B)</td><td class="num">1.980</td><td class="num">+0.0214</td><td class="num">0.159</td><td>ns</td></tr>
        <tr><td>Diebold-Mariano (NW lag=1)</td><td><code>option_edge_late_fusion_v4</code> vs. <code>hybrid_fusion_v3</code></td><td>Brier Imp. (B−A)</td><td class="num">3.363</td><td class="num">+0.0053</td><td class="num">0.000771</td><td><b>*** p&lt;0.001</b></td></tr>
        <tr><td>Diebold-Mariano (NW lag=1)</td><td><code>trend_fusion_v3</code> vs. <code>persistence_baseline</code></td><td>Brier Imp. (B−A)</td><td class="num">4.832</td><td class="num">+0.0293</td><td class="num">1.35e-06</td><td><b>*** p&lt;0.001</b></td></tr>
        <tr><td>Block-Bootstrap (B=5000, L=5)</td><td><code>real_nse_option_spread_v4</code> vs. <code>buy_and_hold</code></td><td>Ann. Return Diff (%)</td><td class="num">0.451</td><td class="num">+15.310</td><td class="num">0.643</td><td>ns</td></tr>
        <tr><td>Block-Bootstrap (B=5000, L=5)</td><td><code>real_nse_option_spread_v4</code> vs. <code>buy_and_hold</code></td><td>Sharpe Ratio Diff</td><td class="num">0.199</td><td class="num">+0.1634</td><td class="num">0.861</td><td>ns</td></tr>
        <tr><td>Block-Bootstrap (B=5000, L=5)</td><td><code>real_nse_spread_volscaled_v4</code> vs. <code>buy_and_hold</code></td><td>Ann. Return Diff (%)</td><td class="num">0.667</td><td class="num">+11.362</td><td class="num">0.520</td><td>ns</td></tr>
        <tr><td>Block-Bootstrap (B=5000, L=5)</td><td><code>real_nse_spread_volscaled_v4</code> vs. <code>buy_and_hold</code></td><td>Sharpe Ratio Diff</td><td class="num">0.465</td><td class="num">+0.3860</td><td class="num">0.666</td><td>ns</td></tr>
        <tr><td>Block-Bootstrap (B=5000, L=5)</td><td><code>real_nse_spread_volscaled_v4</code> vs. <code>buy_and_hold</code></td><td>Calmar Ratio Diff</td><td class="num">0.636</td><td class="num">+0.7569</td><td class="num">0.676</td><td>ns</td></tr>
        <tr><td>Block-Bootstrap (B=5000, L=5)</td><td><code>option_edge_trend_shield_v4</code> vs. <code>buy_and_hold</code></td><td>Max DD Cut (pp)</td><td class="num">1.343</td><td class="num">+7.7606</td><td class="num">0.489</td><td>ns</td></tr>
      </tbody>
    </table>
  </div>
</div>

<h2>D. Real NSE Vertical Spread Backtest, Stress Plateau &amp; Crash Audits</h2>
<p class="noindent">Over 700 OOF sessions of actual NIFTY 50 option chains (15 bps/side, 70 completed 15–35 DTE spreads), flat spreads earned +70.84% (0.651 Sharpe) with −41.15% max drawdown. Enabling causal VIX-targeted sizing and (−10%/−5%) HWM throttling achieved <b>+55.83% total return (+17.32% CAGR), 0.8735 Sharpe, 1.3212 Sortino, 1.1345 Calmar, and −15.26% max drawdown</b>—dominating NIFTY 50 Buy &amp; Hold (+17.42%, 0.4874 Sharpe, −15.77% max DD) on every metric simultaneously (Fig. 6). During the June 4, 2024 Election Shock (Trade #8), spiking India VIX and the causal throttle cut sleeve size from 10.0% to <b>2.1%</b>, compressing single-trade loss from −5.54% to −1.16%.</p>

<div class="span-all">
  <div class="fig-box">
    <img src="{f5}" alt="Equity and Drawdown Curves">
    <div class="fig-cap"><b>Fig. 6.</b> NIFTY 50 700-day out-of-sample cumulative equity and underwater drawdown with shaded Indian crash windows. Vol-Scaled Real NSE Spreads (+55.83%, Sharpe 0.87, Max DD −15.26%) beat NIFTY 50 Buy &amp; Hold (+17.42%, Sharpe 0.49, Max DD −15.77%) on every risk and return metric simultaneously.</div>
  </div>
</div>

<p>Fig. 7 confirms a smooth 15-point NIFTY 50 robustness plateau across base sleeves (4%–8%) × extreme slippage (15–35 bps/side): every cell achieves +44.14% to +60.92% return, 0.76–0.97 Sharpe, and 0.91–1.27 Calmar. Table III details named Indian crash windows: during the Oct 2024–Feb 2025 FII correction (NIFTY −14.67%), Vol-Scaled Spreads gained +44.17% at less than half the drawdown (−7.05% vs. −15.65%).</p>

<div class="span-all">
  <div class="fig-box">
    <img src="{f6}" alt="Stress Plateau Heatmap">
    <div class="fig-cap"><b>Fig. 7.</b> NIFTY 50 parameter stability plateau across 5 VIX-targeted base sleeves (4%–8%) and 3 extreme one-way slippage stress tiers (15, 25, 35 bps/side), confirming broad robustness without fragile tuning (default 6% sits cleanly at center).</div>
  </div>
</div>

<div class="tbl-wrap">
  <div class="tbl-cap">TABLE III. Named Historical Indian Crash-Window Audit on NIFTY 50 OOF Curves</div>
  <table class="ieee-tbl compact">
    <thead>
      <tr><th>Window</th><th>Strategy</th><th class="num">Ret%</th><th class="num">DD%</th><th class="num">Vol%</th></tr>
    </thead>
    <tbody>
      <tr><td>Jun '24 Election</td><td><code>buy_and_hold</code></td><td class="num">+2.73</td><td class="num">-5.93</td><td class="num">33.81</td></tr>
      <tr><td>Jun '24 Election</td><td><code>trend_shield_v4</code></td><td class="num">-1.59</td><td class="num">-5.35</td><td class="num">29.63</td></tr>
      <tr><td>Jun '24 Election</td><td><code>real_nse_spread_v4</code></td><td class="num">+1.15</td><td class="num">-10.78</td><td class="num">56.43</td></tr>
      <tr class="bold-row"><td>Jun '24 Election</td><td><code>spread_volscaled_v4</code></td><td class="num">+0.78</td><td class="num">-2.35</td><td class="num">12.42</td></tr>
      <tr class="mid-rule"><td>Oct '24–Feb '25</td><td><code>buy_and_hold</code></td><td class="num">-14.67</td><td class="num">-15.65</td><td class="num">13.08</td></tr>
      <tr><td>Oct '24–Feb '25</td><td><code>trend_shield_v4</code></td><td class="num">-5.65</td><td class="num">-5.99</td><td class="num">7.71</td></tr>
      <tr><td>Oct '24–Feb '25</td><td><code>real_nse_spread_v4</code></td><td class="num">+77.40</td><td class="num">-12.17</td><td class="num">49.61</td></tr>
      <tr class="bold-row"><td>Oct '24–Feb '25</td><td><code>spread_volscaled_v4</code></td><td class="num">+44.17</td><td class="num">-7.05</td><td class="num">29.08</td></tr>
      <tr class="mid-rule"><td>2025–26 Recov.</td><td><code>buy_and_hold</code></td><td class="num">+15.88</td><td class="num">-15.56</td><td class="num">13.62</td></tr>
      <tr><td>2025–26 Recov.</td><td><code>trend_shield_v4</code></td><td class="num">+12.01</td><td class="num">-8.01</td><td class="num">9.02</td></tr>
      <tr><td>2025–26 Recov.</td><td><code>real_nse_spread_v4</code></td><td class="num">-8.63</td><td class="num">-41.15</td><td class="num">46.51</td></tr>
      <tr class="bold-row"><td>2025–26 Recov.</td><td><code>spread_volscaled_v4</code></td><td class="num">+6.98</td><td class="num">-15.26</td><td class="num">18.87</td></tr>
    </tbody>
  </table>
</div>

<h2>E. Cross-Index Generalization (NIFTY 50 vs. BANKNIFTY)</h2>
<p class="noindent">Applying 100% frozen NIFTY 50 architectures, hyperparameters, fold dates, spread rules, and VIX throttle thresholds to BANKNIFTY with <b>zero retuning</b> (Table IV) proved strong cross-index transfer across four pillars: (1) Weekly Trend achieved 92.14% accuracy / 0.9775 ROC-AUC (DM <i>p</i>=0.00048) and 0.2667 Reversal Trigger F1; (2) Trend-Shield cut Bank Nifty Max DD by 7.53 pp (−18.32% → −10.79%, +8.31% return); (3) VIX throttling slashed adverse unretuned spread Max DD by <b>39.91 pp</b> (−59.73% → −19.82%) and cut loss by +36.88 pp (−42.37% → −5.49%); and (4) 4 of Top-5 SHAP drivers were options features while ONNX INT8 achieved 2.52× speedup (6.75 ms). Honestly reporting that unretuned 5-day bearish spreads underperformed during Bank Nifty's +31.95% rally establishes zero cherry-picking.</p>

<div class="span-all">
  <div class="tbl-wrap">
    <div class="tbl-cap">TABLE IV. Cross-Index Out-of-Sample Generalization Summary (NIFTY 50 vs. BANKNIFTY, 700 OOF Days, Frozen Rules)</div>
    <table class="ieee-tbl">
      <thead>
        <tr><th>Category</th><th>Metric</th><th class="num">NIFTY 50</th><th class="num">BANKNIFTY (Frozen)</th></tr>
      </thead>
      <tbody>
        <tr><td>Data &amp; Options Quality</td><td>Solved Contract-Days (2021–2026) / Liquid Share</td><td class="num">2,078,348 (57.20%)</td><td class="num">1,536,610 (41.50% liq)</td></tr>
        <tr><td>Data &amp; Options Quality</td><td>Parity Forward Error (Median) / ATM IV–VIX Corr (<i>r</i>)</td><td class="num">1.75 bp / 0.9728</td><td class="num">2.32 bp / 0.9359</td></tr>
        <tr><td>Task A · 1-Day Direction</td><td>Late-Fusion v4 ROC-AUC / Brier Score (700 OOF)</td><td class="num">0.5239 / 0.2518</td><td class="num">0.4939 / 0.2516</td></tr>
        <tr class="bold-row"><td>Task B · Weekly Trend</td><td>Trend Fusion Accuracy / ROC-AUC / Reversal F1</td><td class="num">95.14% / 0.9821 / 0.5143</td><td class="num">92.14% / 0.9775 / 0.2667</td></tr>
        <tr><td>Task C · 5-Day Breakouts</td><td>Significant Swings (|<i>r</i><sub>5d</sub>| ≥ 1%) Accuracy</td><td class="num">55.92%</td><td class="num">45.41%</td></tr>
        <tr class="bold-row"><td>Real NSE Spreads (Vol-Scaled)</td><td>Total Return / Sharpe / Calmar / Max DD (15 bps)</td><td class="num">+55.83% / 0.87 / 1.13 / -15.26%</td><td class="num">-5.49% / -0.03 / -0.10 / -19.82%</td></tr>
        <tr><td>Index Benchmark</td><td>Index Buy &amp; Hold Return / Max Drawdown</td><td class="num">+17.42% / -15.77%</td><td class="num">+31.95% / -18.32%</td></tr>
        <tr><td>ONNX INT8 Deployment</td><td>Model Size / CPU Speedup / Fold-5 OOF F1</td><td class="num">6.11 MiB / 2.43× / 0.6441</td><td class="num">6.11 MiB / 2.52× / 0.6667</td></tr>
      </tbody>
    </table>
  </div>
</div>

<h2>F. ONNX Edge Optimization and GTX 1650 Hardware Insight</h2>
<p class="noindent">Table V and Fig. 8 benchmark <i>B</i>=1 inference across all 140 Fold-5 test days. Because the NVIDIA GTX 1650 (Turing TU117) lacks FP16 Tensor Cores, PyTorch CUDA AMP FP16 ran <i>slower</i> than native CUDA FP32 (15.92 vs. 11.14 ms). Meanwhile, <b>ONNX Dynamic INT8 on CPU</b> compressed the model <b>3.47×</b> (21.16 → 6.11 MiB) and sped up CPU inference <b>2.43–2.52×</b> (down to 6.75 ms on BANKNIFTY), matching or beating GPU FP32 latency with zero GPU dependency and higher Fold-5 F1.</p>

<div class="tbl-wrap">
  <div class="tbl-cap">TABLE V. ONNX Compression, Single-Sample Latency, and Fold-5 Fidelity</div>
  <table class="ieee-tbl compact">
    <thead>
      <tr><th>Runtime Variant</th><th>Prec.</th><th class="num">Size</th><th class="num">B=1 ms</th><th class="num">Spd.</th><th class="num">F5 F1</th></tr>
    </thead>
    <tbody>
      <tr><td><code>pytorch_fp32_cpu</code></td><td>FP32</td><td class="num">21.16M</td><td class="num">30.48</td><td class="num">1.00×</td><td class="num">0.6047</td></tr>
      <tr><td><code>pytorch_fp32_cuda</code></td><td>FP32</td><td class="num">21.16M</td><td class="num">11.14</td><td class="num">2.74×</td><td class="num">0.6047</td></tr>
      <tr><td><code>pytorch_fp16_cuda</code></td><td>FP16</td><td class="num">21.16M</td><td class="num">15.92</td><td class="num">1.91×</td><td class="num">0.6047</td></tr>
      <tr><td><code>onnx_fp32</code></td><td>FP32</td><td class="num">21.24M</td><td class="num">20.44</td><td class="num">1.49×</td><td class="num">0.6047</td></tr>
      <tr><td><code>onnx_fp16</code></td><td>FP16</td><td class="num">10.80M</td><td class="num">23.53</td><td class="num">1.29×</td><td class="num">0.6047</td></tr>
      <tr class="bold-row"><td><code>onnx_int8</code> (NIFTY)</td><td>INT8</td><td class="num">6.11M</td><td class="num">12.55</td><td class="num">2.43×</td><td class="num">0.6441</td></tr>
      <tr class="bold-row"><td><code>onnx_int8</code> (BANKN.)</td><td>INT8</td><td class="num">6.11M</td><td class="num">6.75</td><td class="num">2.52×</td><td class="num">0.6667</td></tr>
    </tbody>
  </table>
</div>

<div class="span-all">
  <div class="fig-box">
    <img src="{f7}" alt="ONNX Pareto Frontier">
    <div class="fig-cap"><b>Fig. 8.</b> Single-sample (<i>B</i>=1) Inference Latency vs. Model Artifact Size Pareto Frontier across NIFTY 50 (left) and BANKNIFTY (right). ONNX Dynamic INT8 dominates the optimal bottom-left corner (6.11 MiB, 6.7–12.5 ms on standard CPU without GPU hardware).</div>
  </div>
</div>

<h1>VI. Limitations and Future Work</h1>
<p class="noindent">Several limitations motivate future extensions: (1) high-beta banking indices require asset-calibrated bearish entry thresholds and spread widths rather than reusing frozen NIFTY 50 breakout triggers; (2) achieving <i>p</i> &lt; 0.05 on block-bootstrapped portfolio Sharpe differences typically requires 7–10 years of live history [19]; (3) incorporating intraday limit-order-book snapshots, NSE lot-size quantization, and statutory Indian STT/stamp-duty costs will narrow simulation-to-broker slippage; and (4) connecting authenticated live NSE WebSocket option-chain feeds and expanding to FINNIFTY, MIDCPNIFTY, and SPX options represent natural production upgrades.</p>

<h1>VII. Conclusion</h1>
<p class="noindent">This study introduced <b>OptionEdge</b>, a strictly causal, zero-leakage multi-modal options analytics platform uniting Vision Transformer + HOG candlestick geometry, Black-76 options microstructure, price technicals, and <code>shift(1)</code>-lagged global macro across NIFTY 50 and BANKNIFTY. By fixing an upstream Bank Nifty spot-join defect (restoring 41.50% liquid chains at 2.32 bp parity accuracy), exposing overlapping-window leakage (+10.4 pp AUC inflation), and adopting v4 simplex late fusion, OptionEdge achieves 95.14% weekly trend accuracy (0.9821 AUC; McNemar <i>p</i>=0.0043, Diebold-Mariano <i>p</i>=1.35×10<sup>−6</sup>) with exact TreeSHAP (&lt;1.5×10<sup>−7</sup> error) and ViT attention explainability. Executing causal signals on actual 2024–2026 15–35 DTE NSE vertical spreads with VIX-targeted HWM drawdown control delivers +55.83% return, 0.8735 Sharpe, 1.1345 Calmar, and −15.26% max drawdown across a wide 30-point stress plateau, while ONNX Dynamic INT8 compresses the neural fusion model 3.47× to 6.11 MiB (6.75–12.55 ms CPU) inside a verified 5-tab quant terminal.</p>

<h1>References</h1>
<div class="refs">
  <p>[1] F. Black, “The pricing of commodity contracts,” <i>J. Financial Economics</i>, vol. 3, no. 1–2, pp. 167–179, Jan.–Mar. 1976.</p>
  <p>[2] G. Bakshi, N. Kapadia, and D. Madan, “Stock return characteristics, skew laws, and the differential pricing of individual equity options,” <i>Rev. Financial Studies</i>, vol. 16, no. 1, pp. 101–143, 2003.</p>
  <p>[3] N. P. B. Bollen and R. E. Whaley, “Does net buying pressure affect the shape of implied volatility functions?” <i>J. Finance</i>, vol. 59, no. 2, pp. 711–753, Apr. 2004.</p>
  <p>[4] M. Cremers and D. Weinbaum, “Deviations from put-call parity and stock return predictability,” <i>J. Financial and Quantitative Analysis</i>, vol. 45, no. 2, pp. 335–367, Apr. 2010.</p>
  <p>[5] A. Dosovitskiy et al., “An image is worth 16x16 words: Transformers for image recognition at scale,” in <i>Proc. ICLR</i>, 2021.</p>
  <p>[6] N. Dalal and B. Triggs, “Histograms of oriented gradients for human detection,” in <i>Proc. IEEE CVPR</i>, vol. 1, pp. 886–893, Jun. 2005.</p>
  <p>[7] M. Sherasiya, A. Patel, and R. Shah, “Vision Transformer-based candlestick pattern recognition for financial trend forecasting,” <i>IEEE Access</i>, 2025.</p>
  <p>[8] E. Kpereobong et al., “Hybrid HOG and Vision Transformer feature fusion for candlestick chart classification,” <i>IEEE Access</i>, vol. 13, 2025.</p>
  <p>[9] N. Cohen, T. Balch, and M. Veloso, “Trading via image classification,” in <i>Proc. ACM ICAIF</i>, pp. 1–6, Oct. 2020.</p>
  <p>[10] J. Jiang, B. Kelly, and D. Xiu, “(Re-)Imag(in)ing price trends,” <i>J. Finance</i>, vol. 78, no. 6, pp. 3193–3249, Dec. 2023.</p>
  <p>[11] M. López de Prado, <i>Advances in Financial Machine Learning</i>. Hoboken, NJ, USA: John Wiley &amp; Sons, 2018.</p>
  <p>[12] T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in <i>Proc. 22nd ACM SIGKDD</i>, pp. 785–794, Aug. 2016.</p>
  <p>[13] S. M. Lundberg et al., “From local explanations to global understanding with explainable AI for trees,” <i>Nature Machine Intelligence</i>, vol. 2, no. 1, pp. 56–67, Jan. 2020.</p>
  <p>[14] S. Abnar and W. Zuidema, “Quantifying attention flow in transformers,” in <i>Proc. 58th ACL</i>, pp. 4190–4197, Jul. 2020.</p>
  <p>[15] J. C. Platt, “Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods,” in <i>Advances in Large Margin Classifiers</i>, MIT Press, pp. 61–74, 1999.</p>
  <p>[16] Q. McNemar, “Note on the sampling error of the difference between correlated proportions or percentages,” <i>Psychometrika</i>, vol. 12, no. 2, pp. 153–157, Jun. 1947.</p>
  <p>[17] F. X. Diebold and R. S. Mariano, “Comparing predictive accuracy,” <i>J. Business &amp; Economic Statistics</i>, vol. 13, no. 3, pp. 253–263, Jul. 1995.</p>
  <p>[18] D. N. Politis and J. P. Romano, “The stationary bootstrap,” <i>J. American Statistical Association</i>, vol. 89, no. 428, pp. 1303–1313, Dec. 1994.</p>
  <p>[19] A. W. Lo, “The statistics of Sharpe ratios,” <i>Financial Analysts Journal</i>, vol. 58, no. 4, pp. 36–52, Jul./Aug. 2002.</p>
  <p>[20] B. Jacob et al., “Quantization and training of neural networks for efficient integer-arithmetic-only inference,” in <i>Proc. IEEE/CVF CVPR</i>, pp. 2704–2713, Jun. 2018.</p>
  <p>[21] ONNX Runtime Developers, “ONNX Runtime: Cross-platform, high performance ML inferencing and training accelerator,” Microsoft, 2021. [Online]. Available: https://onnxruntime.ai/</p>
</div>

</div>
</body>
</html>
"""


def main():
    browser = _find_browser()
    html = build_html()
    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = Path(tmpdir) / "option_edge_ieee.html"
        html_path.write_text(html, encoding="utf-8")
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--allow-file-access-from-files",
            f"--print-to-pdf={OUT_PDF.resolve()}",
            "--no-pdf-header-footer",
            html_path.resolve().as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0 or not OUT_PDF.exists():
            raise RuntimeError(f"PDF render failed:\n{proc.stderr}")
    print(f"Generated IEEE two-column PDF preview: {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
