"""Phase 4 Visual Branch (CandlestickViT) & Chart Window/Style Ablation for OptionEdge.

Trains and evaluates `CandlestickViT` (`vit_tiny_patch16_224`, last 2 blocks unfrozen)
across the exact 5 purged walk-forward folds saved in `results/walk_forward_splits.json`.

Outputs:
    - results/vit_oof_predictions.parquet (700 OOF test probabilities aligned 1-to-1 with Phase 3)
    - results/vit_val_predictions.parquet (inner chronological val_idx probabilities for leak-free stacking)
    - models/checkpoints/vit_final.pt     (Fold-5 trained CandlestickViT checkpoint)
    - results/chart_ablation_metrics.csv  (w30_ema vs w15_ema vs w30_plain 5-fold ablation)
    - results/vit_run_meta.json           (GPU peak VRAM & wall-clock metadata)
"""

from __future__ import annotations

import copy
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from charts.render import render_charts  # noqa: E402
from models.multimodal_architectures import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    CandlestickViT,
)
from models.walk_forward import (  # noqa: E402
    WalkForwardFold,
    compute_classification_metrics,
    load_walk_forward_splits,
)

DATASET_PATH = PROJECT_ROOT / "features" / "dataset.parquet"
SPLITS_PATH = PROJECT_ROOT / "results" / "walk_forward_splits.json"
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

SEED = 42
BATCH_SIZE = 16


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def preload_chart_images(dates: pd.Series, chart_dir: Path) -> torch.Tensor:
    """Load all 224x224 RGB PNGs for `dates` into a compact uint8 tensor (N, 3, 224, 224)."""
    imgs: list[np.ndarray] = []
    for dt in pd.to_datetime(dates):
        p = chart_dir / f"{dt.strftime('%Y-%m-%d')}.png"
        if not p.exists():
            raise FileNotFoundError(f"Missing chart PNG: {p}")
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        assert arr.shape == (224, 224, 3), f"Unexpected chart shape {arr.shape} for {p}"
        imgs.append(arr)
    stacked = np.stack(imgs, axis=0)  # (N, 224, 224, 3) uint8
    return torch.from_numpy(stacked).permute(0, 3, 1, 2).contiguous()  # (N, 3, 224, 224)


class ChartImageDataset(Dataset):
    """Zero-augmentation (no horizontal flip!) ImageNet-normalized candlestick dataset."""

    def __init__(
        self,
        images_uint8: torch.Tensor,
        labels: np.ndarray,
        indices: np.ndarray,
    ) -> None:
        self.images = images_uint8
        self.labels = labels.astype(np.float32)
        self.indices = indices.astype(np.int64)
        self.mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        row_idx = int(self.indices[i])
        img = self.images[row_idx].float().div_(255.0)
        img = (img - self.mean) / self.std
        y = torch.tensor(self.labels[row_idx], dtype=torch.float32)
        return img, y


def _predict_probs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> tuple[np.ndarray, float]:
    """Run deterministic evaluation returning probabilities and mean BCE loss."""
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    probs_list: list[np.ndarray] = []
    total_loss = 0.0
    total_n = 0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=False)
            yb = yb.to(device, non_blocking=False).unsqueeze(1)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            probs = torch.sigmoid(logits.float()).squeeze(1).cpu().numpy()
            probs_list.append(probs)
            bs = len(yb)
            total_loss += float(loss.item()) * bs
            total_n += bs

    return np.concatenate(probs_list).astype(np.float64), total_loss / max(total_n, 1)


def train_vit_fold(
    images_uint8: torch.Tensor,
    y: np.ndarray,
    fold: WalkForwardFold,
    device: torch.device,
    *,
    max_epochs: int = 10,
    patience: int = 3,
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
) -> tuple[dict[str, torch.Tensor], np.ndarray, np.ndarray, float]:
    """Train CandlestickViT on one fold strictly using fit_idx + val_idx early stopping."""
    set_seed(seed)
    use_amp = device.type == "cuda"

    fit_ds = ChartImageDataset(images_uint8, y, fold.fit_idx)
    val_ds = ChartImageDataset(images_uint8, y, fold.val_idx)
    test_ds = ChartImageDataset(images_uint8, y, fold.test_idx)

    g = torch.Generator()
    g.manual_seed(seed)
    fit_loader = DataLoader(fit_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = CandlestickViT(pretrained=True, unfreeze_last_n=2).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone_trainable_params(), "lr": 1e-4},
            {"params": model.head_trainable_params(), "lr": 5e-4},
        ],
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0

    for _epoch in range(max_epochs):
        model.train()
        for xb, yb in fit_loader:
            xb = xb.to(device, non_blocking=False)
            yb = yb.to(device, non_blocking=False).unsqueeze(1)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            )
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        _, val_loss = _predict_probs(model, val_loader, device, use_amp)
        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_probs, _ = _predict_probs(model, val_loader, device, use_amp)
    test_probs, _ = _predict_probs(model, test_loader, device, use_amp)

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2) if use_amp else 0.0

    del model, optimizer, scheduler, scaler
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()

    return best_state, val_probs, test_probs, float(peak_mb)


def evaluate_chart_variant(
    variant_name: str,
    window: int,
    style: str,
    chart_dir: Path,
    df: pd.DataFrame,
    folds: list[WalkForwardFold],
    device: torch.device,
    *,
    max_epochs: int = 10,
    patience: int = 3,
    save_primary_artifacts: bool = False,
) -> tuple[dict[str, Any], float]:
    """Run 5-fold walk-forward CandlestickViT evaluation on a chart variant."""
    t0 = time.perf_counter()
    images_uint8 = preload_chart_images(df["date"], chart_dir)
    y = df["target_1d"].to_numpy(dtype=np.int64)

    oof_frames: list[pd.DataFrame] = []
    val_frames: list[pd.DataFrame] = []
    final_state: dict[str, torch.Tensor] | None = None
    max_peak_mb = 0.0

    print(
        f"\n--- Running CandlestickViT [{variant_name}] "
        f"(window={window}, style={style}, epochs={max_epochs}) ---"
    )

    for fold in folds:
        f_t0 = time.perf_counter()
        best_state, val_probs, test_probs, peak_mb = train_vit_fold(
            images_uint8,
            y,
            fold,
            device,
            max_epochs=max_epochs,
            patience=patience,
            seed=SEED + fold.fold,
        )
        max_peak_mb = max(max_peak_mb, peak_mb)

        te_idx = fold.test_idx
        val_idx = fold.val_idx

        oof_frames.append(
            pd.DataFrame(
                {
                    "date": df.loc[te_idx, "date"].values,
                    "row_idx": te_idx,
                    "fold": fold.fold,
                    "target_1d": y[te_idx],
                    "prob_vit_only": test_probs,
                }
            )
        )
        val_frames.append(
            pd.DataFrame(
                {
                    "date": df.loc[val_idx, "date"].values,
                    "row_idx": val_idx,
                    "fold": fold.fold,
                    "target_1d": y[val_idx],
                    "prob_vit_only": val_probs,
                }
            )
        )

        fold_m = compute_classification_metrics(y[te_idx], test_probs)
        print(
            f"  [{variant_name}] Fold {fold.fold}/{len(folds)} ({time.perf_counter() - f_t0:.1f}s) | "
            f"Acc={fold_m['accuracy']:.4f}, AUC={fold_m['roc_auc']:.4f}, "
            f"Brier={fold_m['brier_score']:.4f} | Peak VRAM={peak_mb:.1f} MB"
        )

        if fold.fold == len(folds):
            final_state = best_state

    oof_df = pd.concat(oof_frames, ignore_index=True)
    val_df = pd.concat(val_frames, ignore_index=True)

    if save_primary_artifacts:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        oof_df.to_parquet(RESULTS_DIR / "vit_oof_predictions.parquet", index=False)
        val_df.to_parquet(RESULTS_DIR / "vit_val_predictions.parquet", index=False)
        assert final_state is not None
        torch.save(
            {
                "state_dict": final_state,
                "model_kwargs": {"pretrained": False, "unfreeze_last_n": 2},
                "backbone": "vit_tiny_patch16_224",
                "chart_dir": str(chart_dir.relative_to(PROJECT_ROOT).as_posix()),
                "imagenet_mean": IMAGENET_MEAN,
                "imagenet_std": IMAGENET_STD,
            },
            CHECKPOINT_DIR / "vit_final.pt",
        )
        print(f"  Saved primary ViT checkpoint: {CHECKPOINT_DIR / 'vit_final.pt'}")

    pooled = compute_classification_metrics(oof_df["target_1d"], oof_df["prob_vit_only"])
    fold_ms = [
        compute_classification_metrics(g["target_1d"], g["prob_vit_only"])
        for _, g in oof_df.groupby("fold", sort=True)
    ]

    summary: dict[str, Any] = {
        "variant": variant_name,
        "window": window,
        "style": style,
        "epochs_cap": max_epochs,
        **pooled,
        "accuracy_fold_mean": float(np.mean([m["accuracy"] for m in fold_ms])),
        "accuracy_fold_std": float(np.std([m["accuracy"] for m in fold_ms], ddof=1)),
        "roc_auc_fold_mean": float(np.nanmean([m["roc_auc"] for m in fold_ms])),
        "roc_auc_fold_std": float(np.nanstd([m["roc_auc"] for m in fold_ms], ddof=1)),
        "wall_clock_seconds": round(time.perf_counter() - t0, 2),
    }

    del images_uint8
    gc.collect()
    return summary, max_peak_mb


def ensure_ablation_charts(n_expected: int) -> None:
    """Render charts/w15_ema and charts/w30_plain via charts/render.py if missing."""
    ablation_specs = [
        (15, "ohlc_ema", PROJECT_ROOT / "charts" / "w15_ema"),
        (30, "ohlc_plain", PROJECT_ROOT / "charts" / "w30_plain"),
    ]
    for win, style, out_dir in ablation_specs:
        existing = len(list(out_dir.glob("*.png"))) if out_dir.exists() else 0
        if existing < n_expected:
            print(f"Rendering ablation chart set: window={win}, style={style} -> {out_dir}")
            render_charts(window=win, style=style, update_dataset=False)
        else:
            print(f"Ablation chart set already present ({existing} PNGs): {out_dir}")


def run_vit_branch() -> dict[str, Any]:
    """Execute primary CandlestickViT training + chart window/style ablation."""
    t0 = time.perf_counter()
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(f"=== OptionEdge Phase 4: Visual Branch (device={device} | {device_name}) ===")

    df = pd.read_parquet(DATASET_PATH).sort_values("date", ascending=True).reset_index(drop=True)
    folds = load_walk_forward_splits(SPLITS_PATH)

    # Ensure ablation chart sets exist without touching dataset.parquet's primary chart_path
    ensure_ablation_charts(len(df))

    # 1. Primary w30_ema (10 epochs + patience=3)
    peak_vram_mb = 0.0
    w30_ema_summary, p1 = evaluate_chart_variant(
        "w30_ema",
        30,
        "ohlc_ema",
        PROJECT_ROOT / "charts" / "w30_ema",
        df,
        folds,
        device,
        max_epochs=10,
        patience=3,
        save_primary_artifacts=True,
    )
    peak_vram_mb = max(peak_vram_mb, p1)

    # 2. Window length ablation: w15_ema (6 epochs + patience=3)
    w15_ema_summary, p2 = evaluate_chart_variant(
        "w15_ema",
        15,
        "ohlc_ema",
        PROJECT_ROOT / "charts" / "w15_ema",
        df,
        folds,
        device,
        max_epochs=6,
        patience=3,
        save_primary_artifacts=False,
    )
    peak_vram_mb = max(peak_vram_mb, p2)

    # 3. Rendering style ablation: w30_plain (6 epochs + patience=3)
    w30_plain_summary, p3 = evaluate_chart_variant(
        "w30_plain",
        30,
        "ohlc_plain",
        PROJECT_ROOT / "charts" / "w30_plain",
        df,
        folds,
        device,
        max_epochs=6,
        patience=3,
        save_primary_artifacts=False,
    )
    peak_vram_mb = max(peak_vram_mb, p3)

    chart_ablation_df = pd.DataFrame([w30_ema_summary, w15_ema_summary, w30_plain_summary])
    ablation_path = RESULTS_DIR / "chart_ablation_metrics.csv"
    chart_ablation_df.to_csv(ablation_path, index=False)

    total_time = time.perf_counter() - t0
    meta = {
        "device": f"{device} ({device_name})",
        "peak_vram_mb": round(peak_vram_mb, 2),
        "wall_clock_seconds": round(total_time, 2),
    }
    (RESULTS_DIR / "vit_run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== Chart Window & Style Ablation Summary ===")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print(
        chart_ablation_df[
            [
                "variant",
                "window",
                "style",
                "accuracy",
                "f1",
                "mcc",
                "roc_auc",
                "brier_score",
                "ece",
                "accuracy_fold_mean",
                "accuracy_fold_std",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )
    print(f"\nViT Branch Peak VRAM   : {peak_vram_mb:.1f} MB")
    print(f"ViT Branch Total Time  : {total_time:.2f}s")
    print(f"Saved chart ablation   : {ablation_path}")

    return meta


if __name__ == "__main__":
    run_vit_branch()
