"""Step A1 (Part 3b): BANKNIFTY HOG + Frozen ViT-Tiny Visual Embedding Extraction.

Extracts exact Dalal-Triggs HOG descriptors `(N, 1764)` and frozen
`vit_tiny_patch16_224` embeddings `(N, 192)` (GPU-accelerated on GTX 1650) for all
rows in `features/banknifty_dataset.parquet` using `charts/banknifty_w30_plain/*.png`.

Outputs (strictly isolated from NIFTY 50 files):
  - `features/banknifty_hog_features.npy`    ((N, 1764) float32)
  - `features/banknifty_vit_embeddings.npy`  ((N, 192) float32)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from features.hog_vit import compute_single_hog  # noqa: E402
from models.multimodal_architectures import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402

BN_DATASET_PATH = PROJECT_ROOT / "features" / "banknifty_dataset.parquet"
BN_CHART_DIR = PROJECT_ROOT / "charts" / "banknifty_w30_plain"
BN_HOG_OUT = PROJECT_ROOT / "features" / "banknifty_hog_features.npy"
BN_VIT_OUT = PROJECT_ROOT / "features" / "banknifty_vit_embeddings.npy"


def extract_banknifty_hog_and_vit(
    dataset_path: Path = BN_DATASET_PATH,
    chart_dir: Path = BN_CHART_DIR,
    hog_out: Path = BN_HOG_OUT,
    vit_out: Path = BN_VIT_OUT,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute HOG (N, 1764) and frozen ViT-Tiny (N, 192) visual features aligned 1-to-1."""
    t0 = time.perf_counter()
    df = pd.read_parquet(dataset_path).sort_values("date", ascending=True).reset_index(drop=True)
    dates = pd.to_datetime(df["date"])
    n_rows = len(dates)

    chart_paths = [chart_dir / f"{dt.strftime('%Y-%m-%d')}.png" for dt in dates]
    for p in chart_paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing BANKNIFTY chart: {p}")

    # 1. Exact Dalal-Triggs HOG descriptors (N, 1764)
    print(f"=== Step A1 (3b/4): Extracting BANKNIFTY HOG + ViT Features ({n_rows:,} charts) ===")
    hog_arr = np.stack([compute_single_hog(p) for p in chart_paths], axis=0).astype(np.float32)
    assert hog_arr.shape == (n_rows, 1764), f"Unexpected HOG shape: {hog_arr.shape}"
    assert np.isfinite(hog_arr).all(), "Non-finite values in BANKNIFTY HOG!"
    hog_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(hog_out, hog_arr)
    print(f"Saved HOG features  : {hog_out} {hog_arr.shape} ({time.perf_counter() - t0:.2f}s)")

    # 2. Frozen pretrained vit_tiny_patch16_224 embeddings (N, 192) on GPU
    t1 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = timm.create_model("vit_tiny_patch16_224", pretrained=True, num_classes=0)
    backbone.eval().to(device)

    mean_arr = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std_arr = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)

    embs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, n_rows, batch_size):
            batch_paths = chart_paths[start : start + batch_size]
            batch_np = np.empty((len(batch_paths), 3, 224, 224), dtype=np.float32)
            for j, p in enumerate(batch_paths):
                with Image.open(p) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
                batch_np[j] = (np.transpose(arr, (2, 0, 1)) - mean_arr) / std_arr
            x = torch.from_numpy(batch_np).to(device)
            feat = backbone(x).detach().cpu().numpy().astype(np.float32)
            embs.append(feat)

    if device.type == "cuda":
        torch.cuda.empty_cache()

    vit_arr = np.concatenate(embs, axis=0).astype(np.float32)
    assert vit_arr.shape == (n_rows, 192), f"Unexpected ViT shape: {vit_arr.shape}"
    assert np.isfinite(vit_arr).all(), "Non-finite values in BANKNIFTY ViT embeddings!"
    np.save(vit_out, vit_arr)
    print(f"Saved ViT embeddings: {vit_out} {vit_arr.shape} on {device} ({time.perf_counter() - t1:.2f}s)")
    return hog_arr, vit_arr


if __name__ == "__main__":
    extract_banknifty_hog_and_vit()
