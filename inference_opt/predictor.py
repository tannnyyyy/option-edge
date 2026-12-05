"""Reusable Optimized ONNX Inference Package for OptionEdge (Phases 5 & 6).

Wraps the quantized ONNX MultiModalOptionEdgeNet model + Fold-5 StandardScaler
into a clean low-latency `OptionEdgePredictor` interface suitable for live scoring
and the Phase 6 Streamlit dashboard.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ensemble.fusion_v2 import TOP15_FEATURES  # noqa: E402
from ensemble.fusion_v3 import TOP20_V3_FEATURES  # noqa: E402

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _infer_precision_label(model_path: Path) -> str:
    name = model_path.name.lower()
    if "int8" in name:
        return "INT8"
    if "fp16" in name:
        return "FP16"
    if "fp32" in name:
        return "FP32"
    return "ONNX"


def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


class OptionEdgePredictor:
    """Low-latency ONNX Runtime multi-modal direction predictor for NIFTY 50 options."""

    def __init__(
        self,
        model_path: str | Path = "inference_opt/artifacts/option_edge_int8.onnx",
        scaler_path: str | Path = "models/checkpoints/fusion_scaler_v3.joblib",
        buy_ce_thresh: float = 0.52,
        buy_pe_thresh: float = 0.48,
        feature_config_path: str | Path = "features/feature_config.json",
    ) -> None:
        self.model_path = _resolve_path(model_path)
        self.scaler_path = _resolve_path(scaler_path)
        self.feature_config_path = _resolve_path(feature_config_path)

        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")
        if not self.scaler_path.exists():
            raise FileNotFoundError(f"Scaler not found: {self.scaler_path}")

        self.buy_ce_thresh = float(buy_ce_thresh)
        self.buy_pe_thresh = float(buy_pe_thresh)
        self.model_precision = _infer_precision_label(self.model_path)

        self.scaler = joblib.load(self.scaler_path)
        n_feat = int(getattr(self.scaler, "n_features_in_", len(TOP20_V3_FEATURES)))
        cfg = (
            json.loads(self.feature_config_path.read_text(encoding="utf-8"))
            if self.feature_config_path.exists()
            else {}
        )
        if "top20_feature_cols" in cfg and n_feat == len(cfg["top20_feature_cols"]):
            self.feature_cols: list[str] = list(cfg["top20_feature_cols"])
            asset = str(cfg.get("asset", "")).upper()
            self.default_chart_dir = "charts/banknifty_w30_plain" if asset == "BANKNIFTY" else "charts/w30_plain"
        elif n_feat == len(TOP20_V3_FEATURES):
            self.feature_cols = list(TOP20_V3_FEATURES)
            self.default_chart_dir = "charts/w30_plain"
        elif n_feat == len(TOP15_FEATURES):
            self.feature_cols = list(TOP15_FEATURES)
            self.default_chart_dir = "charts/w30_plain"
        else:
            self.feature_cols = list(cfg["feature_cols"])
            self.default_chart_dir = "charts/w30_ema"

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.provider = self.session.get_providers()[0]

    def _preprocess_image(self, image_path: str | Path) -> np.ndarray:
        p = _resolve_path(image_path)
        if not p.exists():
            raise FileNotFoundError(f"Chart image not found: {p}")
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            if rgb.size != (224, 224):
                rgb = rgb.resize((224, 224), Image.Resampling.LANCZOS)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))
        norm = (chw - IMAGENET_MEAN) / IMAGENET_STD
        return np.ascontiguousarray(norm[None, ...], dtype=np.float32)

    def _preprocess_features(
        self,
        feature_dict_or_array: Mapping[str, float] | Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        if isinstance(feature_dict_or_array, Mapping):
            missing = [c for c in self.feature_cols if c not in feature_dict_or_array]
            if missing:
                raise KeyError(f"Missing required features: {missing[:5]}")
            raw = np.array(
                [float(feature_dict_or_array[c]) for c in self.feature_cols],
                dtype=np.float64,
            ).reshape(1, -1)
        else:
            raw = np.asarray(feature_dict_or_array, dtype=np.float64).reshape(1, -1)
            if raw.shape[1] != len(self.feature_cols):
                raise ValueError(
                    f"Expected {len(self.feature_cols)} tabular features, got {raw.shape[1]}"
                )
        scaled = self.scaler.transform(raw).astype(np.float32)
        return np.ascontiguousarray(scaled, dtype=np.float32)

    def predict_single(
        self,
        image_path: str | Path,
        feature_dict_or_array: Mapping[str, float] | Sequence[float] | np.ndarray,
    ) -> dict[str, Any]:
        """Score one candlestick chart + 41-feature vector and return signal + latency."""
        img_tensor = self._preprocess_image(image_path)
        tab_tensor = self._preprocess_features(feature_dict_or_array)

        t0 = time.perf_counter()
        logit = float(
            self.session.run(
                ["logit"],
                {"image": img_tensor, "tabular": tab_tensor},
            )[0].reshape(-1)[0]
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        prob_up = float(1.0 / (1.0 + np.exp(-np.clip(logit, -60.0, 60.0))))
        if prob_up >= self.buy_ce_thresh:
            signal = "BUY_CE"
        elif prob_up <= self.buy_pe_thresh:
            signal = "BUY_PE"
        else:
            signal = "NO_TRADE"

        confidence = float(abs(prob_up - 0.5) * 2.0)

        return {
            "prob_up": round(prob_up, 6),
            "signal": signal,
            "confidence": round(confidence, 6),
            "latency_ms": round(latency_ms, 3),
            "model_precision": self.model_precision,
        }


if __name__ == "__main__":
    df = pd.read_parquet(PROJECT_ROOT / "features" / "dataset.parquet")
    df["date"] = pd.to_datetime(df["date"])
    target_date = pd.Timestamp("2026-11-25")
    matches = df[df["date"] == target_date]
    row = matches.iloc[0] if not matches.empty else df.iloc[-1]

    predictor = OptionEdgePredictor()
    feature_dict = {col: float(row[col]) for col in predictor.feature_cols}
    dt_str = row["date"].strftime("%Y-%m-%d")
    chart_rel = f"{predictor.default_chart_dir}/{dt_str}.png"

    # Run one warmup call before printing live latency
    _ = predictor.predict_single(chart_rel, feature_dict)
    result = predictor.predict_single(chart_rel, feature_dict)

    print(f"=== OptionEdgePredictor Live Self-Test ({dt_str}) ===")
    print(f"Model    : {predictor.model_path.name} ({predictor.provider})")
    print(f"Chart    : {chart_rel}")
    print(f"Actual   : target_1d={int(row['target_1d'])} (fwd_ret_1d={row['fwd_ret_1d']*100:+.3f}%)")
    print(f"Output   : {json.dumps(result, indent=2)}")
