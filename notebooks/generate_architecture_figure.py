"""Generate a clean 300-DPI IEEE publication-grade System Architecture diagram for OptionEdge."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path("paper_assets/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, title, lines, fc="#ffffff", ec="#1e3a8a", title_bg="#1e3a8a", title_fg="#ffffff", lw=1.1):
    # Main card
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
    )
    ax.add_patch(box)
    # Header bar
    hdr_h = 0.055 if h >= 0.22 else 0.045
    hdr = FancyBboxPatch(
        (x, y + h - hdr_h), w, hdr_h,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor=title_bg, edgecolor=ec, linewidth=0.8, zorder=3
    )
    ax.add_patch(hdr)
    ax.text(
        x + w / 2, y + h - hdr_h / 2, title,
        ha="center", va="center", fontsize=8.0, fontweight="bold",
        color=title_fg, family="DejaVu Sans", zorder=4
    )
    # Body lines
    body_top = y + h - hdr_h - 0.018
    body_h = h - hdr_h - 0.028
    n = len(lines)
    for i, ln in enumerate(lines):
        yy = body_top - (i + 0.5) * (body_h / max(n, 1))
        ax.text(
            x + w / 2, yy, ln,
            ha="center", va="center", fontsize=7.0,
            color="#1e293b", family="DejaVu Sans", zorder=4
        )


def draw_arrow(ax, x1, y1, x2, y2, color="#334155", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=1.25, zorder=5
    )
    ax.add_patch(arr)


def main():
    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Outer frame
    frame = FancyBboxPatch(
        (0.008, 0.02), 0.984, 0.95,
        boxstyle="round,pad=0.008,rounding_size=0.016",
        facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.0, zorder=0
    )
    ax.add_patch(frame)

    ax.text(
        0.50, 0.935,
        "OptionEdge: End-to-End Multi-Modal Options Analytics & Edge Deployment Architecture",
        ha="center", va="center", fontsize=10.2, fontweight="bold",
        color="#0f172a", family="DejaVu Sans"
    )
    ax.text(
        0.50, 0.892,
        "Strict Zero-Leakage Chronological Pipeline  |  NIFTY 50 & BANKNIFTY (1,190 Aligned Sessions; 700 Purged Walk-Forward OOF Days)",
        ha="center", va="center", fontsize=7.5, style="italic",
        color="#475569", family="DejaVu Sans"
    )

    # Row 1 (y = 0.50 .. 0.82)
    y1, h1 = 0.51, 0.32
    draw_box(
        ax, 0.03, y1, 0.19, h1,
        "1. Market & Options Data",
        [
            "NSE F&O Bhavcopy (2021-26)",
            "NIFTY 50 (2.08M liquid)",
            "BANKNIFTY (638K liquid)*",
            "Black-76 Parity Forward",
            "64-Step Bisection IV/Greeks",
            "Global Macro (shift(1) Lag)",
        ],
        fc="#eff6ff", ec="#1d4ed8", title_bg="#1d4ed8"
    )

    draw_box(
        ax, 0.26, y1, 0.21, h1,
        "2. Four-Modality Features",
        [
            "Price & Technicals (17 feat.)",
            "Black-76 Microstructure (18)",
            "  IV Skew, PCR, Gamma Imbal.",
            "Global Macro & Peer RS (14)",
            "30-Bar 224x224 OHLC Charts",
            "Frozen ViT-Tiny + HOG (PCA)",
        ],
        fc="#f0fdfa", ec="#0f766e", title_bg="#0f766e"
    )

    draw_box(
        ax, 0.51, y1, 0.22, h1,
        "3. Purged WF & Late Fusion",
        [
            "5 Expanding Folds (140d/fold)",
            "Strict Purge Gap (1d / 5d)",
            "4 Regularized Domain Experts",
            "v4 Simplex Stacking (val_idx)",
            "Monotonic Platt Calibration",
            "Tasks: 1d | Weekly Trend | 5d",
        ],
        fc="#fffbeb", ec="#b45309", title_bg="#b45309"
    )

    draw_box(
        ax, 0.77, y1, 0.20, h1,
        "4. ONNX Edge Quantization",
        [
            "OptionEdgeV3Net (ViT+Top20)",
            "Baked Platt Calibration Layer",
            "ONNX FP32 / FP16 / Dyn INT8",
            "Size: 21.16 -> 6.11 MiB (3.47x)",
            "CPU: 6.75-12.55 ms (2.5x)",
            "Zero GPU Dependency",
        ],
        fc="#faf5ff", ec="#6d28d9", title_bg="#6d28d9"
    )

    # Row 1 arrows
    draw_arrow(ax, 0.225, y1 + h1 / 2, 0.255, y1 + h1 / 2)
    draw_arrow(ax, 0.475, y1 + h1 / 2, 0.505, y1 + h1 / 2)
    draw_arrow(ax, 0.735, y1 + h1 / 2, 0.765, y1 + h1 / 2)

    # Connector from Row 1 to Row 2
    draw_arrow(ax, 0.62, y1 - 0.006, 0.62, 0.415, color="#1e293b")
    draw_arrow(ax, 0.87, y1 - 0.006, 0.87, 0.415, color="#6d28d9")

    # Row 2 (y = 0.09 .. 0.40)
    y2, h2 = 0.09, 0.31
    draw_box(
        ax, 0.03, y2, 0.21, h2,
        "5. Dual Explainability",
        [
            "Exact Native XGBoost TreeSHAP",
            "Additivity Error < 1.5e-07",
            "On-Demand ViT CLS Attention",
            "Top Drivers: IV Skew, PCR,",
            "  Gap Open, Gamma Imbalance",
        ],
        fc="#ffffff", ec="#334155", title_bg="#334155"
    )

    draw_box(
        ax, 0.275, y2, 0.23, h2,
        "6. Statistical & Leakage Audit",
        [
            "Exact McNemar (p = 0.0043 **)",
            "Diebold-Mariano (p < 0.001 ***)",
            "Circular Block-Bootstrap (5K)",
            "Controlled Random-Split Audit",
            "15/15 Pytest Perturbation Tests",
        ],
        fc="#ffffff", ec="#334155", title_bg="#334155"
    )

    draw_box(
        ax, 0.54, y2, 0.21, h2,
        "7. Real NSE Spread Engine",
        [
            "15-35 DTE Vertical Spreads",
            "15 bps/side + 6.5% RBI T-Bill",
            "VIX Sleeve + (-10%/-5%) HWM",
            "30-Pt Stress Grid & Crash Audit",
            "NIFTY: +55.8% | SR 0.87 | DD -15%",
        ],
        fc="#f0fdf4", ec="#15803d", title_bg="#15803d"
    )

    draw_box(
        ax, 0.78, y2, 0.19, h2,
        "8. 5-Tab Quant Terminal",
        [
            "Dual-Index Switcher (Streamlit)",
            "Live Yahoo Session (~9 ms)",
            "5-Slider What-If Simulator",
            "Clickable Payoff Inspector",
            "SQLite Telemetry & Benchmark",
        ],
        fc="#eff6ff", ec="#0369a1", title_bg="#0369a1"
    )

    # Row 2 horizontal flow links
    draw_arrow(ax, 0.535, y2 + h2 / 2, 0.510, y2 + h2 / 2, color="#475569")
    draw_arrow(ax, 0.270, y2 + h2 / 2, 0.245, y2 + h2 / 2, color="#475569")
    draw_arrow(ax, 0.755, y2 + h2 / 2, 0.775, y2 + h2 / 2, color="#15803d")

    ax.text(
        0.50, 0.042,
        "*Repaired upstream virain/chain.py hardcoded NIFTY spot-join bug on BANKNIFTY (restored 0.0% -> 41.50% liquid rows; 2.32 bp parity error).",
        ha="center", va="center", fontsize=6.8, color="#64748b", family="DejaVu Sans"
    )

    plt.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    png_path = OUT_DIR / "fig0_architecture.png"
    pdf_path = OUT_DIR / "fig0_architecture.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {png_path} and {pdf_path}")


if __name__ == "__main__":
    main()
