"""Step A1 (Part 3a): BANKNIFTY 30-Bar Plain Candlestick Chart Renderer.

Renders strictly backward-looking 30-bar `[t-29, ..., t]` plain candlestick PNGs
(`#0e1117` dark background, green/red candles, zero axes/padding, exact `224x224` RGB)
into `charts/banknifty_w30_plain/YYYY-MM-DD.png` using multiprocessing, attaches
`chart_path` to `features/banknifty_dataset.parquet`, and verifies 25 sampled images.
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from charts.render import IMG_SIZE, _render_single_chart  # noqa: E402

BN_MERGED_PATH = PROJECT_ROOT / "data" / "processed" / "banknifty_merged.parquet"
BN_DATASET_PATH = PROJECT_ROOT / "features" / "banknifty_dataset.parquet"
BN_CHART_DIR = PROJECT_ROOT / "charts" / "banknifty_w30_plain"


def render_banknifty_charts(
    *,
    window: int = 30,
    workers: int | None = None,
    merged_path: Path = BN_MERGED_PATH,
    dataset_path: Path = BN_DATASET_PATH,
    out_dir: Path = BN_CHART_DIR,
) -> dict[str, Any]:
    """Render strictly causal 30-bar plain candlesticks for every row in banknifty_dataset.parquet."""
    t0 = time.perf_counter()
    merged = pd.read_parquet(merged_path).sort_values("date", ascending=True).reset_index(drop=True)
    merged["date"] = pd.to_datetime(merged["date"]).dt.normalize()
    merged["ema_10"] = merged["close"].ewm(span=10, adjust=False).mean()
    merged["ema_20"] = merged["close"].ewm(span=20, adjust=False).mean()

    dataset = pd.read_parquet(dataset_path).sort_values("date", ascending=True).reset_index(drop=True)
    dataset["date"] = pd.to_datetime(dataset["date"]).dt.normalize()

    out_dir.mkdir(parents=True, exist_ok=True)
    date_to_idx = {dt: i for i, dt in enumerate(merged["date"])}

    tasks: list[tuple[Any, ...]] = []
    rel_paths: list[str] = []

    for dt in dataset["date"]:
        end_idx = date_to_idx[dt]
        start_idx = end_idx - window + 1
        if start_idx < 0:
            raise ValueError(f"Insufficient history for {dt}: only {end_idx + 1} bars")
        win_df = merged.iloc[start_idx : end_idx + 1]
        assert len(win_df) == window and win_df["date"].iloc[-1] == dt

        out_file = out_dir / f"{dt.strftime('%Y-%m-%d')}.png"
        rel_paths.append(out_file.relative_to(PROJECT_ROOT).as_posix())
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
                "ohlc_plain",
            )
        )

    n_workers = workers or min(8, max(1, os.cpu_count() or 4))
    print(f"=== Step A1 (3a/4): Rendering {len(tasks):,} BANKNIFTY 30-bar plain charts ({n_workers} workers) ===")
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        list(executor.map(_render_single_chart, tasks, chunksize=16))

    elapsed = time.perf_counter() - t0
    dataset["chart_path"] = rel_paths
    dataset.to_parquet(dataset_path, index=False)

    # PIL integrity verification on 25 evenly spaced sampled PNGs
    sample_indices = np.linspace(0, len(rel_paths) - 1, min(25, len(rel_paths)), dtype=int)
    verified = 0
    for idx in sample_indices:
        p = PROJECT_ROOT / rel_paths[int(idx)]
        with Image.open(p) as im:
            assert im.size == IMG_SIZE, f"Wrong size {im.size} for {p}"
            assert im.mode == "RGB", f"Wrong mode {im.mode} for {p}"
            arr = np.asarray(im, dtype=np.float32)
            assert float(arr.std()) > 5.0, f"Blank chart detected: {p}"
            verified += 1

    print(
        f"Rendered {len(rel_paths):,} PNGs in {elapsed:.1f}s "
        f"({len(rel_paths)/max(elapsed,1e-6):.1f} charts/sec)"
    )
    print(f"PIL verification : {verified}/25 sampled PNGs verified (224x224 RGB, non-blank)")
    print(f"Updated dataset  : {dataset_path} (chart_path attached)")
    return {"chart_count": len(rel_paths), "verified_sample": verified, "elapsed_seconds": elapsed}


if __name__ == "__main__":
    render_banknifty_charts()
