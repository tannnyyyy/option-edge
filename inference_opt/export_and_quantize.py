"""Phase 5 ONNX Export & FP16/INT8 Quantization Pipeline for OptionEdge.

Loads `MultiModalOptionEdgeNet` from `models/checkpoints/multimodal_fusion_final.pt`,
exports and validates:
    - inference_opt/artifacts/option_edge_fp32.onnx
    - inference_opt/artifacts/option_edge_fp16.onnx
    - inference_opt/artifacts/option_edge_int8.onnx

Verifies numerical parity (max & mean absolute probability drift) against PyTorch FP32
on a real out-of-sample Fold-5 test batch.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
from onnxruntime.transformers.float16 import DEFAULT_OP_BLOCK_LIST, convert_float_to_float16
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.multimodal_architectures import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    MultiModalOptionEdgeNet,
    OptionEdgeV2Net,
    OptionEdgeV3Net,
)
from models.walk_forward import load_walk_forward_splits  # noqa: E402

CKPT_PATH = PROJECT_ROOT / "models" / "checkpoints" / "multimodal_fusion_final.pt"
SCALER_V3_PATH = PROJECT_ROOT / "models" / "checkpoints" / "fusion_scaler_v3.joblib"
SCALER_V2_PATH = PROJECT_ROOT / "models" / "checkpoints" / "fusion_scaler_v2.joblib"
SCALER_V1_PATH = PROJECT_ROOT / "models" / "checkpoints" / "fusion_scaler_final.joblib"
DATASET_PATH = PROJECT_ROOT / "features" / "dataset.parquet"
CONFIG_PATH = PROJECT_ROOT / "features" / "feature_config.json"
SPLITS_PATH = PROJECT_ROOT / "results" / "walk_forward_splits.json"
ARTIFACTS_DIR = PROJECT_ROOT / "inference_opt" / "artifacts"


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.clip(x.astype(np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def load_pytorch_fusion_model(
    ckpt_path: Path = CKPT_PATH,
    device: torch.device | str = "cpu",
    disable_fused_attn: bool = False,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load Fold-5 OptionEdgeV3Net / V2Net / MultiModalOptionEdgeNet checkpoint in eval() mode."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_kwargs = dict(ckpt["model_kwargs"])
    model_kwargs["pretrained"] = False

    arch = ckpt.get("arch", "MultiModalOptionEdgeNet")
    if arch == "OptionEdgeV3Net":
        model: torch.nn.Module = OptionEdgeV3Net(**model_kwargs)
    elif arch == "OptionEdgeV2Net":
        model = OptionEdgeV2Net(**model_kwargs)
    else:
        model = MultiModalOptionEdgeNet(**model_kwargs)
    model.load_state_dict(ckpt["state_dict"])

    if disable_fused_attn:
        for mod in model.modules():
            if hasattr(mod, "fused_attn"):
                mod.fused_attn = False

    model.eval().to(device)
    return model, ckpt


def load_fold5_test_tensors(
    n_limit: int | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load scaled Fold-5 test images (N,3,224,224) and tabular vectors (N,D) matching checkpoint."""
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    arch = ckpt.get("arch", "MultiModalOptionEdgeNet")
    if arch == "OptionEdgeV3Net" and SCALER_V3_PATH.exists():
        scaler_path = SCALER_V3_PATH
    elif arch == "OptionEdgeV2Net" and SCALER_V2_PATH.exists():
        scaler_path = SCALER_V2_PATH
    else:
        scaler_path = SCALER_V1_PATH

    df = pd.read_parquet(DATASET_PATH).sort_values("date", ascending=True).reset_index(drop=True)
    if "feature_cols" in ckpt:
        feature_cols: list[str] = list(ckpt["feature_cols"])
    else:
        cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        feature_cols = cfg["feature_cols"]

    chart_dir_rel = ckpt.get("chart_dir", None)
    folds = load_walk_forward_splits(SPLITS_PATH)
    fold5 = folds[-1]
    assert fold5.fold == 5

    te_idx = fold5.test_idx[:n_limit] if n_limit is not None else fold5.test_idx
    scaler = joblib.load(scaler_path)

    X_tab = scaler.transform(df.loc[te_idx, feature_cols].to_numpy(dtype=np.float64)).astype(
        np.float32
    )

    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)

    imgs: list[np.ndarray] = []
    for _, row in df.loc[te_idx].iterrows():
        if chart_dir_rel is not None:
            dt_str = pd.to_datetime(row["date"]).strftime("%Y-%m-%d")
            p = PROJECT_ROOT / chart_dir_rel / f"{dt_str}.png"
        else:
            p = PROJECT_ROOT / str(row["chart_path"])
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))
        imgs.append((chw - mean) / std)

    X_img = np.stack(imgs, axis=0).astype(np.float32)
    meta_df = df.loc[
        te_idx, ["date", "regime_vol", "regime_trend", "fwd_ret_1d", "target_1d", "chart_path"]
    ].copy()
    meta_df["row_idx"] = te_idx
    meta_df = meta_df.reset_index(drop=True)
    return X_img, X_tab, meta_df


def export_fp32_onnx(model: MultiModalOptionEdgeNet, output_path: Path) -> Path:
    """Export MultiModalOptionEdgeNet to validated single-file FP32 ONNX."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_img = torch.randn(2, 3, 224, 224, dtype=torch.float32)
    dummy_tab = torch.randn(2, model.tabular_dim, dtype=torch.float32)

    export_kwargs = dict(
        input_names=["image", "tabular"],
        output_names=["logit"],
        dynamic_axes={
            "image": {0: "batch_size"},
            "tabular": {0: "batch_size"},
            "logit": {0: "batch_size"},
        },
        do_constant_folding=True,
    )

    exported = False
    last_err: Exception | None = None
    for opset in (17, 18):
        try:
            torch.onnx.export(
                model,
                (dummy_img, dummy_tab),
                str(output_path),
                opset_version=opset,
                dynamo=False,
                **export_kwargs,
            )
            exported = True
            print(f"Exported FP32 ONNX with opset={opset}, dynamo=False -> {output_path}")
            break
        except Exception as exc:
            last_err = exc
            print(f"opset={opset} dynamo=False failed ({exc}); trying fallback...")

    if not exported:
        raise RuntimeError(f"ONNX FP32 export failed: {last_err}")

    # Ensure single self-contained ONNX file (no external .data sidecar) and validate
    proto = onnx.load(str(output_path), load_external_data=True)
    onnx.save_model(proto, str(output_path), save_as_external_data=False)
    data_sidecar = Path(str(output_path) + ".data")
    if data_sidecar.exists():
        data_sidecar.unlink()

    onnx.checker.check_model(str(output_path))
    print(f"Validated FP32 ONNX graph via onnx.checker.check_model(): OK ({output_path.stat().st_size / 1e6:.2f} MB)")
    return output_path


def _topological_sort_graph(model: onnx.ModelProto) -> onnx.ModelProto:
    """Ensure ONNX graph nodes are strictly topologically sorted (required after FP16 Cast insertion)."""
    graph = model.graph
    available: set[str] = (
        {inp.name for inp in graph.input}
        | {init.name for init in graph.initializer}
        | {""}
    )
    remaining = list(graph.node)
    sorted_nodes = []

    while remaining:
        progressed = False
        next_remaining = []
        for node in remaining:
            if all(inp in available for inp in node.input):
                sorted_nodes.append(node)
                for out in node.output:
                    if out:
                        available.add(out)
                progressed = True
            else:
                next_remaining.append(node)
        if not progressed:
            # Preserve original order for any residual nodes
            sorted_nodes.extend(next_remaining)
            break
        remaining = next_remaining

    del graph.node[:]
    graph.node.extend(sorted_nodes)
    return model


def convert_to_fp16_onnx(fp32_path: Path, fp16_path: Path) -> Path:
    """Convert FP32 ONNX to FP16 keeping I/O and normalization/softmax ops in FP32."""
    model_fp32 = onnx.load(str(fp32_path))
    op_block_list = sorted(
        set(DEFAULT_OP_BLOCK_LIST)
        | {
            "LayerNormalization",
            "SimplifiedLayerNormalization",
            "SkipLayerNormalization",
            "Softmax",
            "ReduceMean",
            "Pow",
            "Sqrt",
            "Div",
        }
    )
    model_fp16 = convert_float_to_float16(
        model_fp32,
        keep_io_types=True,
        op_block_list=op_block_list,
    )
    model_fp16 = _topological_sort_graph(model_fp16)
    onnx.save_model(model_fp16, str(fp16_path), save_as_external_data=False)
    onnx.checker.check_model(str(fp16_path))
    print(f"Converted & validated FP16 ONNX: OK ({fp16_path.stat().st_size / 1e6:.2f} MB)")
    return fp16_path


def quantize_to_int8_onnx(fp32_path: Path, int8_path: Path) -> Path:
    """Pre-process and apply dynamic QInt8 quantization to MatMul/Gemm layers."""
    with tempfile.TemporaryDirectory() as tmpdir:
        prep_path = Path(tmpdir) / "option_edge_prep.onnx"
        quant_pre_process(
            input_model=str(fp32_path),
            output_model_path=str(prep_path),
            skip_optimization=False,
            skip_onnx_shape=False,
            skip_symbolic_shape=False,
        )
        quantize_dynamic(
            model_input=str(prep_path),
            model_output=str(int8_path),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QInt8,
        )

    onnx.checker.check_model(str(int8_path))
    print(f"Quantized & validated INT8 ONNX: OK ({int8_path.stat().st_size / 1e6:.2f} MB)")
    return int8_path


def verify_onnx_parity(
    pt_model: MultiModalOptionEdgeNet,
    onnx_paths: dict[str, Path],
    X_img: np.ndarray,
    X_tab: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Verify probability parity of each ONNX artifact vs PyTorch FP32 on a real test batch."""
    with torch.no_grad():
        pt_logits = pt_model(torch.from_numpy(X_img), torch.from_numpy(X_tab)).numpy()
    pt_probs = _sigmoid_np(pt_logits).reshape(-1)
    assert np.isfinite(pt_probs).all(), "Non-finite PyTorch FP32 probabilities!"

    parity: dict[str, dict[str, float]] = {}
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    for name, path in onnx_paths.items():
        sess = ort.InferenceSession(
            str(path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        out = sess.run(["logit"], {"image": X_img, "tabular": X_tab})[0]
        probs = _sigmoid_np(out).reshape(-1)
        assert np.isfinite(probs).all(), f"Non-finite probabilities in {name}!"
        diffs = np.abs(probs - pt_probs)
        parity[name] = {
            "size_mb": round(path.stat().st_size / (1024.0**2), 4),
            "max_abs_prob_diff": float(diffs.max()),
            "mean_abs_prob_diff": float(diffs.mean()),
        }
        print(
            f"  Parity [{name:9s}] | size={parity[name]['size_mb']:6.2f} MB | "
            f"max_abs_prob_diff={parity[name]['max_abs_prob_diff']:.6e} | "
            f"mean_abs_prob_diff={parity[name]['mean_abs_prob_diff']:.6e}"
        )

    return parity


def run_export_and_quantize() -> dict[str, Any]:
    """Run full Phase 5 export, FP16 conversion, INT8 quantization, and parity verification."""
    print("=== OptionEdge Phase 5: ONNX Export & Quantization ===")
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load PyTorch reference model (standard timm forward for ground-truth parity)
    pt_ref_model, _ = load_pytorch_fusion_model(CKPT_PATH, device="cpu", disable_fused_attn=False)
    # Load export model with explicit QK^T attention for universal ONNX FP16/INT8 compatibility
    pt_export_model, _ = load_pytorch_fusion_model(CKPT_PATH, device="cpu", disable_fused_attn=True)

    fp32_path = export_fp32_onnx(pt_export_model, ARTIFACTS_DIR / "option_edge_fp32.onnx")
    fp16_path = convert_to_fp16_onnx(fp32_path, ARTIFACTS_DIR / "option_edge_fp16.onnx")
    int8_path = quantize_to_int8_onnx(fp32_path, ARTIFACTS_DIR / "option_edge_int8.onnx")

    print("\nVerifying numerical parity on real Fold-5 test batch (batch_size=16)...")
    X_img_b16, X_tab_b16, _ = load_fold5_test_tensors(n_limit=16)
    parity = verify_onnx_parity(
        pt_ref_model,
        {
            "onnx_fp32": fp32_path,
            "onnx_fp16": fp16_path,
            "onnx_int8": int8_path,
        },
        X_img_b16,
        X_tab_b16,
    )

    pt_size_mb = CKPT_PATH.stat().st_size / (1024.0**2)
    print(f"\nFile Size Summary (PyTorch checkpoint = {pt_size_mb:.2f} MB):")
    for name, info in parity.items():
        ratio = pt_size_mb / max(info["size_mb"], 1e-6)
        print(f"  {name:10s}: {info['size_mb']:6.2f} MB ({ratio:.2f}x smaller than PyTorch FP32)")

    return {
        "fp32_path": str(fp32_path),
        "fp16_path": str(fp16_path),
        "int8_path": str(int8_path),
        "parity": parity,
    }


if __name__ == "__main__":
    run_export_and_quantize()
