"""Phase 4 Late-Fusion Neural Head, Hybrid Stacking, Hybrid Blend & Attention Overlays.

Builds three multi-modal models strictly aligned on the 700 OOF test days from
`results/walk_forward_splits.json`:
    - Model A (`late_fusion_net`): End-to-end MultiModalOptionEdgeNet (ViT + 41-d Tabular MLP)
    - Model B (`hybrid_stacking`): Leak-free LogisticRegression(C=0.1) meta-learner fit strictly
      on inner `val_idx` probabilities of [vit_only, logreg, rf, xgb, lstm, tab_transformer]
    - Model C (`hybrid_blend`):    Zero-meta-parameter probability blend
      (35% vit_only + 35% late_fusion_net + 30% mean(logreg, rf, xgb))

Outputs:
    - models/checkpoints/multimodal_fusion_final.pt
    - models/checkpoints/fusion_scaler_final.joblib
    - models/checkpoints/hybrid_stacking_final.joblib
    - results/multimodal_oof_predictions.parquet
    - results/ablation_metrics.csv
    - results/multimodal_regime_metrics.csv
    - results/vit_attention_samples/*.png (3 Fold-5 test attention overlays)
    - SQLite log entry in option_edge.db (`phase4_multimodal`)
"""

from __future__ import annotations

import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.db import DEFAULT_DB_PATH, log_phase4_results  # noqa: E402
from models.multimodal_architectures import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    MultiModalOptionEdgeNet,
)
from models.tabular import SEQ_LEN, build_sequences, train_sequence_model  # noqa: E402
from models.tabular_architectures import TabularLSTM, TabularTransformer  # noqa: E402
from models.vit_branch import preload_chart_images  # noqa: E402
from models.walk_forward import (  # noqa: E402
    WalkForwardFold,
    compute_classification_metrics,
    load_walk_forward_splits,
)

DATASET_PATH = PROJECT_ROOT / "features" / "dataset.parquet"
CONFIG_PATH = PROJECT_ROOT / "features" / "feature_config.json"
SPLITS_PATH = PROJECT_ROOT / "results" / "walk_forward_splits.json"
TABULAR_OOF_PATH = PROJECT_ROOT / "results" / "tabular_oof_predictions.parquet"
VIT_OOF_PATH = PROJECT_ROOT / "results" / "vit_oof_predictions.parquet"
VIT_VAL_PATH = PROJECT_ROOT / "results" / "vit_val_predictions.parquet"
CHART_ABLATION_PATH = PROJECT_ROOT / "results" / "chart_ablation_metrics.csv"
VIT_META_PATH = PROJECT_ROOT / "results" / "vit_run_meta.json"

CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
ATTN_DIR = RESULTS_DIR / "vit_attention_samples"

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


class MultiModalDataset(Dataset):
    """Aligned (224x224 ImageNet-normalized chart, scaled 41-d tabular vector, label) dataset."""

    def __init__(
        self,
        images_uint8: torch.Tensor,
        X_scaled: np.ndarray,
        labels: np.ndarray,
        indices: np.ndarray,
    ) -> None:
        self.images = images_uint8
        self.X_scaled = X_scaled.astype(np.float32)
        self.labels = labels.astype(np.float32)
        self.indices = indices.astype(np.int64)
        self.mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row_idx = int(self.indices[i])
        img = self.images[row_idx].float().div_(255.0)
        img = (img - self.mean) / self.std
        tab = torch.from_numpy(self.X_scaled[row_idx])
        y = torch.tensor(self.labels[row_idx], dtype=torch.float32)
        return img, tab, y


def _predict_multimodal(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> tuple[np.ndarray, float]:
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    probs_list: list[np.ndarray] = []
    total_loss = 0.0
    total_n = 0

    with torch.no_grad():
        for img_b, tab_b, yb in loader:
            img_b = img_b.to(device, non_blocking=False)
            tab_b = tab_b.to(device, non_blocking=False)
            yb = yb.to(device, non_blocking=False).unsqueeze(1)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(img_b, tab_b)
                loss = criterion(logits, yb)
            probs = torch.sigmoid(logits.float()).squeeze(1).cpu().numpy()
            probs_list.append(probs)
            bs = len(yb)
            total_loss += float(loss.item()) * bs
            total_n += bs

    return np.concatenate(probs_list).astype(np.float64), total_loss / max(total_n, 1)


def train_late_fusion_fold(
    images_uint8: torch.Tensor,
    X_raw: np.ndarray,
    y: np.ndarray,
    fold: WalkForwardFold,
    device: torch.device,
    *,
    max_epochs: int = 10,
    patience: int = 3,
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
) -> tuple[dict[str, torch.Tensor], StandardScaler, np.ndarray, np.ndarray, float]:
    """Train MultiModalOptionEdgeNet end-to-end on one fold with zero-leakage scaling."""
    set_seed(seed)
    use_amp = device.type == "cuda"

    # Fit StandardScaler strictly on fit_idx only
    scaler = StandardScaler()
    scaler.fit(X_raw[fold.fit_idx])
    X_scaled = scaler.transform(X_raw).astype(np.float32)

    fit_ds = MultiModalDataset(images_uint8, X_scaled, y, fold.fit_idx)
    val_ds = MultiModalDataset(images_uint8, X_scaled, y, fold.val_idx)
    test_ds = MultiModalDataset(images_uint8, X_scaled, y, fold.test_idx)

    g = torch.Generator()
    g.manual_seed(seed)
    fit_loader = DataLoader(fit_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = MultiModalOptionEdgeNet(
        tabular_dim=X_raw.shape[1],
        pretrained=True,
        unfreeze_last_n=2,
    ).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone_trainable_params(), "lr": 1e-4},
            {"params": model.head_trainable_params(), "lr": 5e-4},
        ],
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0

    for _epoch in range(max_epochs):
        model.train()
        for img_b, tab_b, yb in fit_loader:
            img_b = img_b.to(device, non_blocking=False)
            tab_b = tab_b.to(device, non_blocking=False)
            yb = yb.to(device, non_blocking=False).unsqueeze(1)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(img_b, tab_b)
                loss = criterion(logits, yb)
            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            )
            grad_scaler.step(optimizer)
            grad_scaler.update()
        scheduler.step()

        _, val_loss = _predict_multimodal(model, val_loader, device, use_amp)
        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_probs, _ = _predict_multimodal(model, val_loader, device, use_amp)
    test_probs, _ = _predict_multimodal(model, test_loader, device, use_amp)

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2) if use_amp else 0.0

    del model, optimizer, scheduler, grad_scaler
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()

    return best_state, scaler, val_probs, test_probs, float(peak_mb)


def compute_inner_val_tabular_probs(
    X_raw: np.ndarray,
    y: np.ndarray,
    fold: WalkForwardFold,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Extract strictly leak-free inner `val_idx` probabilities for all 5 tabular models.

    Every scaler and base model is trained strictly on `fit_idx` and evaluated on `val_idx`
    (zero leakage from `test_idx` or `val_idx` labels).
    """
    fit_idx = fold.fit_idx
    val_idx = fold.val_idx
    te_idx = fold.test_idx

    scaler_fit = StandardScaler()
    scaler_fit.fit(X_raw[fit_idx])
    X_all_scaled = scaler_fit.transform(X_raw)
    X_fit = X_all_scaled[fit_idx]
    X_val = X_all_scaled[val_idx]

    # 1. Logistic Regression (fit strictly on fit_idx)
    lr = LogisticRegression(C=0.1, max_iter=1000, random_state=SEED)
    lr.fit(X_fit, y[fit_idx])
    p_lr_val = lr.predict_proba(X_val)[:, 1]

    # 2. Random Forest (fit strictly on fit_idx)
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=15,
        random_state=SEED,
        n_jobs=-1,
    )
    rf.fit(X_fit, y[fit_idx])
    p_rf_val = rf.predict_proba(X_val)[:, 1]

    # 3. XGBoost (exact Phase 3 fit_idx / val_idx protocol)
    xgb = XGBClassifier(
        n_estimators=400,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        eval_metric="logloss",
        early_stopping_rounds=30,
        random_state=SEED,
        n_jobs=-1,
        tree_method="hist",
    )
    xgb.fit(X_fit, y[fit_idx], eval_set=[(X_val, y[val_idx])], verbose=False)
    p_xgb_val = xgb.predict_proba(X_val)[:, 1]

    # 4 & 5. LSTM & TabularTransformer (exact Phase 3 fit_idx / val_idx protocol)
    X_fit_seq, y_fit_seq, _ = build_sequences(X_all_scaled, y, fit_idx, SEQ_LEN)
    X_val_seq, y_val_seq, _ = build_sequences(X_all_scaled, y, val_idx, SEQ_LEN)
    X_te_seq, _, _ = build_sequences(X_all_scaled, y, te_idx, SEQ_LEN)

    lstm_kwargs = {
        "input_dim": X_raw.shape[1],
        "hidden_size": 64,
        "num_layers": 2,
        "dropout": 0.3,
    }
    _, p_lstm_val, _ = train_sequence_model(
        TabularLSTM,
        lstm_kwargs,
        X_fit_seq,
        y_fit_seq,
        X_val_seq,
        y_val_seq,
        X_te_seq,
        device,
        seed=SEED + fold.fold,
    )

    trans_kwargs = {
        "input_dim": X_raw.shape[1],
        "d_model": 64,
        "nhead": 4,
        "num_layers": 2,
        "dim_feedforward": 128,
        "dropout": 0.2,
        "max_seq_len": 64,
    }
    _, p_trans_val, _ = train_sequence_model(
        TabularTransformer,
        trans_kwargs,
        X_fit_seq,
        y_fit_seq,
        X_val_seq,
        y_val_seq,
        X_te_seq,
        device,
        seed=SEED + 100 + fold.fold,
    )

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "logistic_regression": p_lr_val,
        "random_forest": p_rf_val,
        "xgboost": p_xgb_val,
        "lstm": p_lstm_val,
        "tabular_transformer": p_trans_val,
    }


def generate_attention_overlays(
    final_model: MultiModalOptionEdgeNet,
    df: pd.DataFrame,
    oof_df: pd.DataFrame,
    device: torch.device,
    out_dir: Path = ATTN_DIR,
) -> list[Path]:
    """Generate 3 Fold-5 test ViT attention-overlay PNGs (Bullish CE, Bearish PE, High-Vol)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fold5 = oof_df[oof_df["fold"] == 5].merge(
        df[["row_idx", "vix_close", "chart_path"]]
        if "row_idx" in df.columns
        else df.assign(row_idx=np.arange(len(df)))[["row_idx", "vix_close", "chart_path"]],
        on="row_idx",
        how="left",
    )

    # 1. Bullish CE day: target_1d == 1 and bull trend, highest predicted P(Up)
    bull_cand = fold5[(fold5["target_1d"] == 1) & (fold5["regime_trend"] == "bull")]
    if bull_cand.empty:
        bull_cand = fold5[fold5["target_1d"] == 1]
    bull_row = bull_cand.sort_values("prob_late_fusion_net", ascending=False).iloc[0]

    # 2. Bearish PE day: target_1d == 0 and bear trend, lowest predicted P(Up)
    bear_cand = fold5[
        (fold5["target_1d"] == 0)
        & (fold5["regime_trend"] == "bear")
        & (fold5["row_idx"] != bull_row["row_idx"])
    ]
    if bear_cand.empty:
        bear_cand = fold5[(fold5["target_1d"] == 0) & (fold5["row_idx"] != bull_row["row_idx"])]
    bear_row = bear_cand.sort_values("prob_late_fusion_net", ascending=True).iloc[0]

    # 3. High-Vol day: regime_vol == high_vol, highest VIX, distinct from first two
    hv_cand = fold5[
        (fold5["regime_vol"] == "high_vol")
        & (~fold5["row_idx"].isin([bull_row["row_idx"], bear_row["row_idx"]]))
    ]
    if hv_cand.empty:
        hv_cand = fold5[~fold5["row_idx"].isin([bull_row["row_idx"], bear_row["row_idx"]])]
    hv_row = hv_cand.sort_values("vix_close", ascending=False).iloc[0]

    selections = [
        ("bullish_ce", bull_row),
        ("bearish_pe", bear_row),
        ("high_vol", hv_row),
    ]

    mean_t = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1).to(device)
    std_t = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1).to(device)

    saved_paths: list[Path] = []
    final_model.eval()
    for tag, row in selections:
        date_str = pd.to_datetime(row["date"]).strftime("%Y-%m-%d")
        chart_file = PROJECT_ROOT / str(row["chart_path"])
        with Image.open(chart_file) as im:
            rgb_np = np.asarray(im.convert("RGB"), dtype=np.uint8)

        img_t = (
            torch.from_numpy(rgb_np).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        )
        img_norm = (img_t - mean_t) / std_t
        attn_map = final_model.extract_last_attention(img_norm)[0].cpu().numpy()  # (224, 224)

        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), dpi=150)
        fig.patch.set_facecolor("#0e1117")

        axes[0].imshow(rgb_np)
        axes[0].set_title("30-Bar Candlestick Input", color="#e2e8f0", fontsize=10, pad=6)
        axes[0].axis("off")

        axes[1].imshow(rgb_np)
        axes[1].imshow(attn_map, cmap="inferno", alpha=0.52, vmin=0.0, vmax=1.0)
        axes[1].set_title("ViT Last-Block CLS Attention", color="#e2e8f0", fontsize=10, pad=6)
        axes[1].axis("off")

        actual_lbl = "UP (CE)" if int(row["target_1d"]) == 1 else "DOWN (PE)"
        fig.suptitle(
            f"OptionEdge ViT Attention [{tag.upper()}] — {date_str} | "
            f"P(Up)={row['prob_late_fusion_net']:.3f} | Actual={actual_lbl} | "
            f"VIX={row['vix_close']:.2f} ({row['regime_vol']}, {row['regime_trend']})",
            color="#f8fafc",
            fontsize=9.5,
            y=0.98,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        out_file = out_dir / f"{tag}_{date_str}.png"
        fig.savefig(out_file, facecolor="#0e1117", bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(out_file)

    return saved_paths


def run_fusion(db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Run Phase 4 late fusion, hybrid stacking, hybrid blend, ablations, and attention maps."""
    t0 = time.perf_counter()
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(f"=== OptionEdge Phase 4: Multi-Modal Fusion & Stacking (device={device} | {device_name}) ===")

    df = pd.read_parquet(DATASET_PATH).sort_values("date", ascending=True).reset_index(drop=True)
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    feature_cols: list[str] = cfg["feature_cols"]
    folds = load_walk_forward_splits(SPLITS_PATH)

    tab_oof = pd.read_parquet(TABULAR_OOF_PATH)
    vit_oof = pd.read_parquet(VIT_OOF_PATH)
    vit_val = pd.read_parquet(VIT_VAL_PATH)

    # Strict 1-to-1 alignment check between Phase 3 tabular OOF and Phase 4 ViT OOF
    assert len(tab_oof) == len(vit_oof) == 700, "Expected 700 aligned OOF test rows"
    assert (tab_oof["row_idx"].values == vit_oof["row_idx"].values).all(), "row_idx mismatch!"
    assert (
        pd.to_datetime(tab_oof["date"]).values == pd.to_datetime(vit_oof["date"]).values
    ).all(), "date mismatch between tabular OOF and ViT OOF!"

    X_raw = df[feature_cols].to_numpy(dtype=np.float64)
    y = df["target_1d"].to_numpy(dtype=np.int64)
    images_uint8 = preload_chart_images(df["date"], PROJECT_ROOT / "charts" / "w30_ema")

    stack_base_models = [
        "vit_only",
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lstm",
        "tabular_transformer",
    ]

    late_fusion_probs_list: list[np.ndarray] = []
    hybrid_stack_probs_list: list[np.ndarray] = []

    final_fusion_state: dict[str, torch.Tensor] | None = None
    final_fusion_scaler: StandardScaler | None = None
    final_stack_model: LogisticRegression | None = None
    peak_vram_mb = 0.0

    for fold in folds:
        f_t0 = time.perf_counter()

        # Model A: End-to-End Late-Fusion Neural Network
        best_state, fold_scaler, _lf_val, lf_test, f_peak_mb = train_late_fusion_fold(
            images_uint8,
            X_raw,
            y,
            fold,
            device,
            max_epochs=10,
            patience=3,
            batch_size=BATCH_SIZE,
            seed=SEED + 200 + fold.fold,
        )
        peak_vram_mb = max(peak_vram_mb, f_peak_mb)
        late_fusion_probs_list.append(lf_test)

        # Model B: Leak-free Hybrid Stacking meta-classifier fit strictly on inner val_idx
        val_tab_probs = compute_inner_val_tabular_probs(X_raw, y, fold, device)
        vit_val_fold = vit_val[vit_val["fold"] == fold.fold].sort_values("row_idx")
        assert (vit_val_fold["row_idx"].values == fold.val_idx).all(), "val_idx alignment mismatch!"

        X_val_meta = np.column_stack(
            [
                vit_val_fold["prob_vit_only"].to_numpy(dtype=np.float64),
                val_tab_probs["logistic_regression"],
                val_tab_probs["random_forest"],
                val_tab_probs["xgboost"],
                val_tab_probs["lstm"],
                val_tab_probs["tabular_transformer"],
            ]
        )
        y_val_meta = y[fold.val_idx]

        tab_test_fold = tab_oof[tab_oof["fold"] == fold.fold].sort_values("row_idx")
        vit_test_fold = vit_oof[vit_oof["fold"] == fold.fold].sort_values("row_idx")
        assert (tab_test_fold["row_idx"].values == fold.test_idx).all()
        assert (vit_test_fold["row_idx"].values == fold.test_idx).all()

        X_test_meta = np.column_stack(
            [
                vit_test_fold["prob_vit_only"].to_numpy(dtype=np.float64),
                tab_test_fold["prob_logistic_regression"].to_numpy(dtype=np.float64),
                tab_test_fold["prob_random_forest"].to_numpy(dtype=np.float64),
                tab_test_fold["prob_xgboost"].to_numpy(dtype=np.float64),
                tab_test_fold["prob_lstm"].to_numpy(dtype=np.float64),
                tab_test_fold["prob_tabular_transformer"].to_numpy(dtype=np.float64),
            ]
        )

        meta_lr = LogisticRegression(C=0.1, max_iter=1000, random_state=SEED)
        meta_lr.fit(X_val_meta, y_val_meta)
        stack_test = meta_lr.predict_proba(X_test_meta)[:, 1]
        hybrid_stack_probs_list.append(stack_test)

        lf_m = compute_classification_metrics(y[fold.test_idx], lf_test)
        st_m = compute_classification_metrics(y[fold.test_idx], stack_test)
        print(
            f"  Fold {fold.fold}/{len(folds)} ({time.perf_counter() - f_t0:.1f}s) | "
            f"LateFusion AUC={lf_m['roc_auc']:.4f} (Acc={lf_m['accuracy']:.4f}) | "
            f"HybridStack AUC={st_m['roc_auc']:.4f} (Acc={st_m['accuracy']:.4f}) | "
            f"Peak VRAM={f_peak_mb:.1f} MB"
        )

        if fold.fold == len(folds):
            final_fusion_state = best_state
            final_fusion_scaler = fold_scaler
            final_stack_model = meta_lr

    # Save Fold-5 checkpoints for Phase 5 ONNX export & Phase 6 Streamlit
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    assert final_fusion_state is not None and final_fusion_scaler is not None and final_stack_model is not None

    fusion_ckpt_path = CHECKPOINT_DIR / "multimodal_fusion_final.pt"
    torch.save(
        {
            "state_dict": final_fusion_state,
            "model_kwargs": {
                "tabular_dim": len(feature_cols),
                "pretrained": False,
                "unfreeze_last_n": 2,
            },
            "feature_cols": feature_cols,
            "backbone": "vit_tiny_patch16_224",
            "imagenet_mean": IMAGENET_MEAN,
            "imagenet_std": IMAGENET_STD,
        },
        fusion_ckpt_path,
    )
    fusion_scaler_path = CHECKPOINT_DIR / "fusion_scaler_final.joblib"
    joblib.dump(final_fusion_scaler, fusion_scaler_path)

    stack_ckpt_path = CHECKPOINT_DIR / "hybrid_stacking_final.joblib"
    joblib.dump(
        {
            "meta_model": final_stack_model,
            "base_models": stack_base_models,
        },
        stack_ckpt_path,
    )

    # Assemble aligned 700-row multimodal OOF predictions dataframe
    oof = tab_oof.copy()
    oof["prob_vit_only"] = vit_oof["prob_vit_only"].to_numpy(dtype=np.float64)
    oof["prob_late_fusion_net"] = np.concatenate(late_fusion_probs_list)
    oof["prob_hybrid_stacking"] = np.concatenate(hybrid_stack_probs_list)

    # Model C: Calibrated probability blend (zero meta-parameters)
    top_tab_mean = (
        oof["prob_logistic_regression"]
        + oof["prob_random_forest"]
        + oof["prob_xgboost"]
    ) / 3.0
    oof["prob_hybrid_blend"] = (
        0.35 * oof["prob_vit_only"]
        + 0.35 * oof["prob_late_fusion_net"]
        + 0.30 * top_tab_mean
    )

    assert int(oof.isna().sum().sum()) == 0, "Nulls found in multimodal_oof_predictions!"
    oof_path = RESULTS_DIR / "multimodal_oof_predictions.parquet"
    oof.to_parquet(oof_path, index=False)

    # Complete Modality Ablation Table on exact same 700 OOF days
    model_specs = [
        ("majority_baseline", "baseline"),
        ("prev_direction_baseline", "baseline"),
        ("logistic_regression", "tabular_only"),
        ("random_forest", "tabular_only"),
        ("xgboost", "tabular_only"),
        ("lstm", "tabular_only"),
        ("tabular_transformer", "tabular_only"),
        ("tabular_ensemble", "tabular_only"),
        ("vit_only", "visual_only"),
        ("late_fusion_net", "multimodal_fusion"),
        ("hybrid_stacking", "multimodal_fusion"),
        ("hybrid_blend", "multimodal_fusion"),
    ]

    ablation_rows: list[dict[str, Any]] = []
    for m_name, modality in model_specs:
        col = f"prob_{m_name}"
        pooled = compute_classification_metrics(oof["target_1d"], oof[col])
        fold_ms = [
            compute_classification_metrics(g["target_1d"], g[col])
            for _, g in oof.groupby("fold", sort=True)
        ]
        ablation_rows.append(
            {
                "modality": modality,
                "model": m_name,
                **pooled,
                "accuracy_fold_mean": float(np.mean([fm["accuracy"] for fm in fold_ms])),
                "accuracy_fold_std": float(np.std([fm["accuracy"] for fm in fold_ms], ddof=1)),
                "roc_auc_fold_mean": float(np.nanmean([fm["roc_auc"] for fm in fold_ms])),
                "roc_auc_fold_std": float(np.nanstd([fm["roc_auc"] for fm in fold_ms], ddof=1)),
            }
        )

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_path = RESULTS_DIR / "ablation_metrics.csv"
    ablation_df.to_csv(ablation_path, index=False)

    # Regime & per-fold breakdown for Phase 4 models
    mm_models = ["vit_only", "late_fusion_net", "hybrid_stacking", "hybrid_blend"]
    regime_rows: list[dict[str, Any]] = []
    for m_name in mm_models:
        col = f"prob_{m_name}"
        for fold_id, g in oof.groupby("fold", sort=True):
            m = compute_classification_metrics(g["target_1d"], g[col])
            regime_rows.append(
                {"model": m_name, "slice_type": "fold", "slice_value": f"fold_{fold_id}", **m}
            )
        for reg_col in ["regime_vol", "regime_trend"]:
            for reg_val, g in oof.groupby(reg_col, sort=True):
                m = compute_classification_metrics(g["target_1d"], g[col])
                regime_rows.append(
                    {"model": m_name, "slice_type": reg_col, "slice_value": str(reg_val), **m}
                )

    regime_df = pd.DataFrame(regime_rows)
    regime_path = RESULTS_DIR / "multimodal_regime_metrics.csv"
    regime_df.to_csv(regime_path, index=False)

    # Generate 3 sample ViT attention overlay PNGs from Fold 5 test dates
    final_model = MultiModalOptionEdgeNet(
        tabular_dim=len(feature_cols),
        pretrained=False,
        unfreeze_last_n=2,
    ).to(device)
    final_model.load_state_dict({k: v.to(device) for k, v in final_fusion_state.items()})
    attn_paths = generate_attention_overlays(final_model, df, oof, device, out_dir=ATTN_DIR)
    del final_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    fusion_time = time.perf_counter() - t0
    vit_meta = json.loads(VIT_META_PATH.read_text(encoding="utf-8")) if VIT_META_PATH.exists() else {}
    combined_peak_vram = max(peak_vram_mb, float(vit_meta.get("peak_vram_mb", 0.0)))
    combined_wall_clock = fusion_time + float(vit_meta.get("wall_clock_seconds", 0.0))

    chart_ablation_records = (
        pd.read_csv(CHART_ABLATION_PATH).to_dict(orient="records")
        if CHART_ABLATION_PATH.exists()
        else []
    )

    best_idx = int(ablation_df["roc_auc"].idxmax())
    best_model = str(ablation_df.loc[best_idx, "model"])
    best_auc = float(ablation_df.loc[best_idx, "roc_auc"])

    log_id = log_phase4_results(
        target_col="target_1d",
        n_splits=len(folds),
        total_oof_samples=len(oof),
        device=f"{device} ({device_name})",
        peak_vram_mb=combined_peak_vram,
        wall_clock_seconds=combined_wall_clock,
        best_model_by_auc=best_model,
        best_roc_auc=best_auc,
        ablation_metrics=ablation_df.to_dict(orient="records"),
        chart_ablation=chart_ablation_records,
        db_path=db_path,
    )

    print("\n=== Phase 4 Multi-Modal Fusion Complete ===")
    print(f"Fusion wall-clock time   : {fusion_time:.2f}s (combined Phase 4: {combined_wall_clock:.2f}s)")
    print(f"Peak GPU VRAM            : {combined_peak_vram:.1f} MB")
    print(f"SQLite phase4 log id     : {log_id} ({db_path})")
    print(f"Saved fusion checkpoint  : {fusion_ckpt_path}")
    print(f"Saved fusion scaler      : {fusion_scaler_path}")
    print(f"Saved stacking meta-model: {stack_ckpt_path}")
    print(f"Saved attention overlays : {[p.name for p in attn_paths]}")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    print("\n--- Modality Ablation Table (target_1d, n=700 OOF) ---")
    print(
        ablation_df[
            [
                "modality",
                "model",
                "accuracy",
                "precision",
                "recall",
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

    print("\n--- Multi-Modal Regime Breakdown (regime_vol & regime_trend) ---")
    reg_only = regime_df[regime_df["slice_type"] != "fold"]
    print(
        reg_only[
            ["model", "slice_type", "slice_value", "n_samples", "accuracy", "f1", "roc_auc", "brier_score"]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    return {
        "fusion_time": fusion_time,
        "combined_wall_clock": combined_wall_clock,
        "peak_vram_mb": combined_peak_vram,
        "log_id": log_id,
        "attn_paths": [str(p) for p in attn_paths],
    }


if __name__ == "__main__":
    run_fusion()
