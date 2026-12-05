# OptionEdge

**Multi-Modal Vision Transformer (`vit_tiny_patch16_224`) + HOG + Black-76 Options Microstructure + Global Macro Lead-Lag Hybrid Ensemble for NIFTY 50 & BANKNIFTY Options Analytics with ONNX FP16/INT8 Optimization**

> **Disclaimer:** Academic research prototype only — not financial advice.

---

## Verified Cross-Index Highlights (700 Strictly Out-of-Sample Days: `2024-01-16` → `2026-11-25`)

| Pillar | NIFTY 50 | BANKNIFTY (Frozen Rules) | Verification |
|---|---|---|---|
| **Black-76 Options Quality** | `57.20%` liquid · `1.75 bp` parity · `r = 0.9728` | `41.50%` liquid · `2.32 bp` parity · `r = 0.9359` | Put-call parity vs. monthly futures + 64-step solver (`< 2.1e-11`) |
| **Weekly Trend Regime (`trend_fusion_v3`)** | **95.14% Acc · 0.9821 AUC · 0.5143 Rev. F1** | **92.14% Acc · 0.9775 AUC · 0.2667 Rev. F1** | DM Brier vs. Persistence: `p < 0.001 ***` on both indices |
| **Vol-Scaled Real 15–35 DTE Spreads** | **+55.83% · Sharpe 0.87 · Max DD -15.26% · Calmar 1.13** | `-5.49%` · Max DD `-19.82%` (**-39.91 pp** DD cut vs. flat) | Stress-tested across `4–8%` sleeves × `15–35 bps` slippage |
| **Trend-Shield v4** | `+8.77%` · Max DD **`-8.01%`** (vs `-15.77%` B&H) | `+8.31%` · Max DD **`-10.79%`** (vs `-18.32%` B&H) | Transfers zero-retuned across both Indian indices |
| **Dual Explainability** | Exact TreeSHAP (`1.45e-07` err) + ViT Attention | Exact TreeSHAP (`4.47e-08` err) + ViT Attention | Options microstructure ranks Top-5 on both indices |
| **ONNX INT8 Deployment** | **`6.11 MiB` (`3.47×` smaller) · `2.43×` CPU** | **`6.11 MiB` (`3.47×` smaller) · `2.52×` CPU (`6.75 ms`)** | Beats GTX 1650 CUDA FP32 (`7.76 ms`) on CPU alone |
| **Automated Audit Suite** | **15 / 15 `pytest` Passing** | Strict file & SQLite isolation | Mathematical causality perturbation proofs |

---

## Quick Start

### 1. One-Command Project Health & Verification (`verify_all.py`)
```powershell
.\.venv\Scripts\python.exe verify_all.py
```
Verifies all 61 required NIFTY 50, BANKNIFTY, ONNX, and `paper_assets/` artifacts, checks SQLite table integrity, runs live ONNX INT8 sanity inference on both indices, and executes all `15/15` `pytest` checks.

### 2. Launch the Dual-Index 5-Tab Quant Terminal
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
Features a minimalist `NIFTY 50 | BANKNIFTY` sidebar switcher, Tab 1 Historical Replay & Live Yahoo Finance ONNX INT8 Inference + What-If Stress Simulator, Tab 2 Cross-Index Generalization + 4-Modality Simplex Weights + Statistical Significance + Leakage Audit, Tab 3 Purged Walk-Forward & Regimes, Tab 4 Clickable Real NSE Vertical Spread Payoff Inspector + Stress Plateau & Crash-Window Audits, and Tab 5 Live 50-Iteration PyTorch vs. ONNX INT8 CPU Benchmark.

### 3. Regenerate 300 DPI Publication Assets & Stress Audits
```powershell
.\.venv\Scripts\python.exe backtest/stress_test.py
.\.venv\Scripts\python.exe notebooks/export_paper_assets.py
```

---

## Repository Structure

```text
option_edge/
├── app.py                              # Minimalist 5-tab dual-index Streamlit quant terminal
├── verify_all.py                       # Single-command artifact, SQLite, ONNX & 15-test audit
├── data/
│   ├── ingest.py / banknifty_ingest.py # Daily NIFTY 50 & BANKNIFTY options + spot ingestion
│   ├── banknifty_chain_builder.py      # Fixed Black-76 forward/IV/Greeks solver & validator
│   ├── macro.py                        # Strict shift(1) global macro + peer-index lead-lag
│   └── db.py                           # SQLite telemetry & isolated Bank Nifty tables
├── features/
│   ├── engineer.py / banknifty_engineer.py
│   └── hog_vit.py / banknifty_hog_vit.py
├── charts/
│   └── render.py / banknifty_render.py # Strictly causal [t-29..t] 224x224 plain candlesticks
├── models/
│   ├── walk_forward.py                 # Purged expanding-window walk-forward splitter
│   ├── multimodal_architectures.py     # OptionEdgeV3Net (Frozen ViT + Top-20 + Platt)
│   ├── explainability.py / stat_tests.py
│   └── banknifty_explain_and_stats.py
├── ensemble/
│   ├── fusion_v2.py / fusion_v3.py / fusion_v4.py
│   └── banknifty_pipeline.py           # Frozen-hyperparameter Bank Nifty 5-fold pipeline
├── inference_opt/
│   ├── export_and_quantize.py / benchmark.py / predictor.py
│   ├── banknifty_onnx.py               # Bank Nifty FP32/FP16/INT8 export & cross-index table
│   └── live_session.py                 # On-demand Yahoo Finance + in-memory chart + INT8 live scorer
├── backtest/
│   ├── engine.py / banknifty_engine.py # Real 15-35 DTE NSE spreads + VIX/HWM risk throttle
│   └── stress_test.py                  # Parameter stability plateau & named crash-window audits
├── notebooks/
│   └── export_paper_assets.py          # 300 DPI white-background PNG/PDF + IEEE LaTeX exporter
├── paper_assets/
│   ├── figures/                        # 7 publication figures (300 DPI PNG + vector PDF)
│   └── tables/                         # 5 ready-to-paste IEEE LaTeX tables (.tex)
├── results/                            # Verified NIFTY 50, BANKNIFTY & cross-index artifacts
└── tests/test_pipeline.py              # 15 automated zero-leakage, causality, SHAP & ONNX tests
```

See [results/evaluation_report.md](results/evaluation_report.md) for detailed empirical tables and methodology notes.
