"""Phase 2 Candlestick Chart Renderer for OptionEdge.

Renders strictly backward-looking W-bar candlestick charts [t-W+1, ..., t]
as exact 224x224 RGB PNGs using mplfinance (Agg backend) + ProcessPoolExecutor,
updates features/dataset.parquet with relative `chart_path` values, and logs
the Phase 2 artifact summary into option_edge.db.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import mplfinance as mpf  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.db import DEFAULT_DB_PATH, log_phase2_artifacts  # noqa: E402

MERGED_PARQUET = PROJECT_ROOT / "data" / "processed" / "nifty_merged.parquet"
DATASET_PARQUET = PROJECT_ROOT / "features" / "dataset.parquet"
FEATURE_CONFIG = PROJECT_ROOT / "features" / "feature_config.json"

BG_COLOR = "#0e1117"
UP_COLOR = "#26a69a"
DOWN_COLOR = "#ef5350"
EMA10_COLOR = "#38bdf8"
EMA20_COLOR = "#f59e0b"
IMG_SIZE = (224, 224)


def _get_mpf_style():
    mc = mpf.make_marketcolors(
        up=UP_COLOR,
        down=DOWN_COLOR,
        edge="inherit",
        wick="inherit",
        ohlc="inherit",
    )
    return mpf.make_mpf_style(
        marketcolors=mc,
        facecolor=BG_COLOR,
        figcolor=BG_COLOR,
        gridstyle="",
        y_on_right=False,
        rc={
            "axes.edgecolor": BG_COLOR,
            "axes.linewidth": 0,
            "xtick.color": BG_COLOR,
            "ytick.color": BG_COLOR,
            "figure.facecolor": BG_COLOR,
            "axes.facecolor": BG_COLOR,
            "savefig.facecolor": BG_COLOR,
            "savefig.edgecolor": BG_COLOR,
        },
    )


def _render_single_chart(task: tuple[Any, ...]) -> str:
    """Worker function to render one exact 224x224 RGB PNG candlestick chart."""
    (
        dates_ns,
        opens,
        highs,
        lows,
        closes,
        ema10,
        ema20,
        out_path_str,
        style_name,
    ) = task

    idx = pd.DatetimeIndex(dates_ns)
    ohlc = pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes},
        index=idx,
    )

    mpf_style = _get_mpf_style()
    plot_kwargs: dict[str, Any] = {
        "type": "candle",
        "style": mpf_style,
        "volume": False,
        "axisoff": True,
        "figsize": (2.24, 2.24),
        "tight_layout": False,
        "scale_padding": 0.0,
        "returnfig": True,
        "update_width_config": {
            "candle_linewidth": 0.8,
            "candle_width": 0.65,
        },
    }

    if style_name == "ohlc_ema":
        addplots = [
            mpf.make_addplot(ema10, color=EMA10_COLOR, width=1.1),
            mpf.make_addplot(ema20, color=EMA20_COLOR, width=1.1),
        ]
        plot_kwargs["addplot"] = addplots

    fig, axes = mpf.plot(ohlc, **plot_kwargs)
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

    out_path = Path(out_path_str)
    img.save(out_path, format="PNG", optimize=False)
    plt.close(fig)
    return out_path_str


def render_charts(
    *,
    window: int = 30,
    style: str = "ohlc_ema",
    workers: int | None = None,
    update_dataset: bool = True,
    merged_path: Path = MERGED_PARQUET,
    dataset_path: Path = DATASET_PARQUET,
    config_path: Path = FEATURE_CONFIG,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Render candlestick charts for every date in features/dataset.parquet."""
    if style not in ("ohlc_ema", "ohlc_plain"):
        raise ValueError(f"Unsupported style: {style}")
    if window < 5:
        raise ValueError(f"Window must be >= 5, got {window}")

    t0 = time.perf_counter()

    merged = pd.read_parquet(merged_path).sort_values("date", ascending=True).reset_index(drop=True)
    merged["date"] = pd.to_datetime(merged["date"]).dt.normalize()

    # Strictly backward EMAs computed on full history so every bar t uses only <= t
    merged["ema_10"] = merged["close"].ewm(span=10, adjust=False).mean()
    merged["ema_20"] = merged["close"].ewm(span=20, adjust=False).mean()

    dataset = pd.read_parquet(dataset_path).sort_values("date", ascending=True).reset_index(drop=True)
    dataset["date"] = pd.to_datetime(dataset["date"]).dt.normalize()

    style_suffix = "ema" if style == "ohlc_ema" else "plain"
    out_dir = PROJECT_ROOT / "charts" / f"w{window}_{style_suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    date_to_idx = {dt: i for i, dt in enumerate(merged["date"])}

    tasks: list[tuple[Any, ...]] = []
    rel_paths: list[str] = []

    for dt in dataset["date"]:
        if dt not in date_to_idx:
            raise KeyError(f"Date {dt} in dataset.parquet not found in nifty_merged.parquet")
        end_idx = date_to_idx[dt]
        start_idx = end_idx - window + 1
        if start_idx < 0:
            raise ValueError(
                f"Date {dt.strftime('%Y-%m-%d')} has only {end_idx + 1} bars (< window={window})"
            )

        # Strictly [t - window + 1, ..., t] inclusive — zero bars from t+1 or later
        win_df = merged.iloc[start_idx : end_idx + 1]
        assert len(win_df) == window
        assert win_df["date"].iloc[-1] == dt

        date_str = dt.strftime("%Y-%m-%d")
        out_file = out_dir / f"{date_str}.png"
        rel_path = out_file.relative_to(PROJECT_ROOT).as_posix()
        rel_paths.append(rel_path)

        tasks.append(
            (
                win_df["date"].to_numpy(),
                win_df["open"].to_numpy(dtype=np.float64),
                win_df["high"].to_numpy(dtype=np.float64),
                win_df["low"].to_numpy(dtype=np.float64),
                win_df["close"].to_numpy(dtype=np.float64),
                win_df["ema_10"].to_numpy(dtype=np.float64),
                win_df["ema_20"].to_numpy(dtype=np.float64),
                str(out_file),
                style,
            )
        )

    n_workers = workers or min(8, max(1, (os.cpu_count() or 4)))
    print(
        f"Rendering {len(tasks)} charts ({window}-bar, style={style}) "
        f"into {out_dir} using {n_workers} workers..."
    )

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        # Materialize all futures to ensure every chart completed without error
        list(executor.map(_render_single_chart, tasks, chunksize=16))

    elapsed = time.perf_counter() - t0

    # Attach chart_path column and re-save features/dataset.parquet only when requested
    if update_dataset:
        dataset["chart_path"] = rel_paths
        dataset.to_parquet(dataset_path, index=False)

    # Load feature_config.json to log full Phase 2 summary in SQLite
    config = json.loads(config_path.read_text(encoding="utf-8"))
    target_cols = config["target_cols"]
    regime_cols = config["regime_cols"]
    feature_cols = config["feature_cols"]

    class_balance = {
        col: {
            "up_count": int((dataset[col] == 1).sum()),
            "down_count": int((dataset[col] == 0).sum()),
            "up_pct": round(float((dataset[col] == 1).mean() * 100.0), 2),
            "down_pct": round(float((dataset[col] == 0).mean() * 100.0), 2),
        }
        for col in target_cols
    }
    regime_distribution = {
        col: {str(k): int(v) for k, v in dataset[col].value_counts().items()}
        for col in regime_cols
    }

    log_id = log_phase2_artifacts(
        dataset_path=dataset_path,
        feature_config_path=config_path,
        row_count=len(dataset),
        feature_count=len(feature_cols),
        date_start=dataset["date"].min().strftime("%Y-%m-%d"),
        date_end=dataset["date"].max().strftime("%Y-%m-%d"),
        class_balance=class_balance,
        regime_distribution=regime_distribution,
        chart_style=style,
        chart_window=window,
        chart_dir=out_dir,
        chart_count=len(rel_paths),
        chart_resolution=f"{IMG_SIZE[0]}x{IMG_SIZE[1]} RGB",
        render_seconds=elapsed,
        db_path=db_path,
    )

    print("=== OptionEdge Phase 2 Chart Rendering Complete ===")
    print(f"Charts rendered : {len(rel_paths)}")
    print(f"Output dir      : {out_dir}")
    print(f"Wall-clock time : {elapsed:.2f}s ({len(rel_paths) / max(elapsed, 1e-6):.1f} charts/sec)")
    print(f"Updated parquet : {dataset_path if update_dataset else '(skipped --no-update-dataset)'}")
    print(f"SQLite log id   : {log_id}")

    return {
        "chart_count": len(rel_paths),
        "out_dir": str(out_dir),
        "elapsed_seconds": elapsed,
        "log_id": log_id,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render OptionEdge 224x224 candlestick charts.")
    parser.add_argument("--window", type=int, default=30, help="Lookback bar window (default: 30)")
    parser.add_argument(
        "--style",
        type=str,
        default="ohlc_ema",
        choices=["ohlc_ema", "ohlc_plain"],
        help="Chart style (default: ohlc_ema)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of worker processes (default: min(8, cpu_count))",
    )
    parser.add_argument(
        "--no-update-dataset",
        action="store_true",
        help="Do not overwrite chart_path in features/dataset.parquet",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    render_charts(
        window=args.window,
        style=args.style,
        workers=args.workers,
        update_dataset=not args.no_update_dataset,
    )
