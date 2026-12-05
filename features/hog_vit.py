"""Phase v3 HOG + ViT Multi-Modal Visual Descriptors (Kpereobong et al., 2025, IEEE Access).

Implements pure NumPy/SciPy Histogram of Oriented Gradients (HOG) descriptors on all
1,190 `charts/w30_plain/*.png` images alongside frozen `vit_tiny_patch16_224` 192-dim
embeddings:
    - Resize to 64x64 grayscale [0, 1]
    - Horizontal & vertical gradients via scipy.ndimage.sobel
    - 8x8 pixel cells, 9 unsigned orientation bins [0, pi) with bilinear bin voting
    - 2x2 cell overlapping block L2-Hys normalization -> 7*7*2*2*9 = 1,764-dim HOG vector

Outputs:
    - features/hog_features.npy     ((1190, 1764) float32)
    - features/vit_embeddings.npy   ((1190, 192) float32)

Provides strictly fold-isolated `fit_transform_visual_pca(...)` helper fitting
StandardScaler + PCA(12) on ViT embeddings and StandardScaler + PCA(8) on HOG
descriptors strictly inside each fold's `fit_idx`.
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import sobel
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ensemble.fusion_v2 import (  # noqa: E402
    EMBED_CACHE_PATH,
    PLAIN_CHART_DIR,
    extract_frozen_vit_embeddings,
)

DATASET_PATH = PROJECT_ROOT / "features" / "dataset.parquet"
HOG_OUT_PATH = PROJECT_ROOT / "features" / "hog_features.npy"
VIT_OUT_PATH = PROJECT_ROOT / "features" / "vit_embeddings.npy"


def compute_single_hog(
    image_path: Path,
    img_size: int = 64,
    cell_size: int = 8,
    n_bins: int = 9,
) -> np.ndarray:
    """Compute Dalal-Triggs HOG descriptor (1,764-d for 64x64, 8x8 cells, 9 bins, 2x2 blocks)."""
    with Image.open(image_path) as im:
        gray = im.convert("L").resize((img_size, img_size), Image.Resampling.BILINEAR)
        arr = np.asarray(gray, dtype=np.float32) / 255.0

    gx = sobel(arr, axis=1, mode="nearest")
    gy = sobel(arr, axis=0, mode="nearest")

    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)  # unsigned orientations in [0, pi)

    bin_width = np.pi / n_bins
    bin_float = ang / bin_width
    bin_lo = np.floor(bin_float).astype(np.int32) % n_bins
    bin_hi = (bin_lo + 1) % n_bins
    frac = bin_float - np.floor(bin_float)
    w_lo = mag * (1.0 - frac)
    w_hi = mag * frac

    n_cells = img_size // cell_size  # 8
    hist = np.zeros((n_cells, n_cells, n_bins), dtype=np.float32)

    # Reshape into (n_cells, cell_size, n_cells, cell_size) -> (n_cells, n_cells, cell_size*cell_size)
    b_lo_c = bin_lo.reshape(n_cells, cell_size, n_cells, cell_size).transpose(0, 2, 1, 3).reshape(n_cells, n_cells, -1)
    b_hi_c = bin_hi.reshape(n_cells, cell_size, n_cells, cell_size).transpose(0, 2, 1, 3).reshape(n_cells, n_cells, -1)
    w_lo_c = w_lo.reshape(n_cells, cell_size, n_cells, cell_size).transpose(0, 2, 1, 3).reshape(n_cells, n_cells, -1)
    w_hi_c = w_hi.reshape(n_cells, cell_size, n_cells, cell_size).transpose(0, 2, 1, 3).reshape(n_cells, n_cells, -1)

    for b in range(n_bins):
        hist[:, :, b] = (
            np.where(b_lo_c == b, w_lo_c, 0.0).sum(axis=-1)
            + np.where(b_hi_c == b, w_hi_c, 0.0).sum(axis=-1)
        )

    # 2x2 cell block L2-Hys normalization -> (7, 7, 36) -> flattened (1764,)
    n_blocks = n_cells - 1
    blocks = np.empty((n_blocks, n_blocks, 4 * n_bins), dtype=np.float32)
    eps = 1e-6
    for r in range(n_blocks):
        for c in range(n_blocks):
            blk = hist[r : r + 2, c : c + 2, :].reshape(-1)
            norm1 = np.sqrt(np.dot(blk, blk) + eps * eps)
            blk = np.minimum(blk / norm1, 0.2)
            norm2 = np.sqrt(np.dot(blk, blk) + eps * eps)
            blocks[r, c, :] = blk / norm2

    return blocks.reshape(-1)


def build_hog_and_vit_features() -> tuple[np.ndarray, np.ndarray]:
    """Extract HOG descriptors and cache frozen ViT embeddings for all 1,190 charts."""
    t0 = time.perf_counter()
    df = pd.read_parquet(DATASET_PATH).sort_values("date", ascending=True).reset_index(drop=True)
    dates = pd.to_datetime(df["date"])

    print(f"=== OptionEdge v3: Extracting HOG + ViT Visual Descriptors ({len(dates)} charts) ===")
    hog_list: list[np.ndarray] = []
    for dt in dates:
        p = PLAIN_CHART_DIR / f"{dt.strftime('%Y-%m-%d')}.png"
        if not p.exists():
            raise FileNotFoundError(f"Missing plain chart PNG: {p}")
        hog_list.append(compute_single_hog(p))

    hog_arr = np.stack(hog_list, axis=0).astype(np.float32)
    assert hog_arr.shape == (len(dates), 1764), f"Unexpected HOG shape: {hog_arr.shape}"
    assert np.isfinite(hog_arr).all(), "Non-finite values in HOG descriptors!"

    HOG_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(HOG_OUT_PATH, hog_arr)
    print(f"Saved HOG descriptors : {HOG_OUT_PATH} {hog_arr.shape} in {time.perf_counter() - t0:.2f}s")

    # Reuse cached frozen ViT embeddings (or extract if absent) and save to features/vit_embeddings.npy
    if EMBED_CACHE_PATH.exists():
        shutil.copy2(EMBED_CACHE_PATH, VIT_OUT_PATH)
        vit_arr = np.load(VIT_OUT_PATH).astype(np.float32)
    else:
        vit_arr = extract_frozen_vit_embeddings(dates, PLAIN_CHART_DIR, VIT_OUT_PATH)
    assert vit_arr.shape == (len(dates), 192), f"Unexpected ViT embedding shape: {vit_arr.shape}"
    assert np.isfinite(vit_arr).all(), "Non-finite values in ViT embeddings!"
    print(f"Saved ViT embeddings  : {VIT_OUT_PATH} {vit_arr.shape}")

    return hog_arr, vit_arr


def fit_transform_visual_pca(
    vit_embs: np.ndarray,
    hog_feats: np.ndarray,
    fit_idx: np.ndarray,
    *,
    vit_dim: int = 12,
    hog_dim: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit StandardScaler + PCA strictly on fit_idx for ViT (12-d) and HOG (8-d)."""
    vit_scaler = StandardScaler()
    vit_scaler.fit(vit_embs[fit_idx])
    vit_scaled = vit_scaler.transform(vit_embs)
    vit_pca = PCA(n_components=vit_dim, random_state=seed)
    vit_pca.fit(vit_scaled[fit_idx])
    vit_out = vit_pca.transform(vit_scaled).astype(np.float64)

    hog_scaler = StandardScaler()
    hog_scaler.fit(hog_feats[fit_idx])
    hog_scaled = hog_scaler.transform(hog_feats)
    hog_pca = PCA(n_components=hog_dim, random_state=seed)
    hog_pca.fit(hog_scaled[fit_idx])
    hog_out = hog_pca.transform(hog_scaled).astype(np.float64)

    return vit_out, hog_out


if __name__ == "__main__":
    build_hog_and_vit_features()
