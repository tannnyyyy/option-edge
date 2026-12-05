"""Phase 5 Precision-vs-Latency & Accuracy Retention Benchmark for OptionEdge.

Benchmarks 6 inference variants strictly on the 140 out-of-sample Fold-5 test days
(2026-05-05 to 2026-11-25):
    1. pytorch_fp32_cpu
    2. pytorch_fp32_cuda
    3. pytorch_fp16_cuda
    4. onnx_fp32
    5. onnx_fp16
    6. onnx_int8

Protocol:
    - 20 warmup runs + 200 timed runs at batch_size=1 and batch_size=16
    - Explicit torch.cuda.synchronize() around CUDA timings
    - Exact execution provider labeled for every variant
    - Full 140-sample Fold-5 probability drift and classification metric verification

Outputs:
    - results/inference_benchmark.csv
    - results/fold5_quantized_predictions.parquet
    - SQLite log entry in option_edge.db (`phase5_inference_benchmarks`)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.db import DEFAULT_DB_PATH, log_phase5_benchmark  # noqa: E402
from inference_opt.export_and_quantize import (  # noqa: E402
    ARTIFACTS_DIR,
    CKPT_PATH,
    _sigmoid_np,
    load_fold5_test_tensors,
    load_pytorch_fusion_model,
)
from models.walk_forward import compute_classification_metrics  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / "results"
WARMUP_RUNS = 20
TIMED_RUNS = 200


def _time_callable(
    fn: Callable[[], Any],
    *,
    warmup: int = WARMUP_RUNS,
    runs: int = TIMED_RUNS,
    sync_cuda: bool = False,
) -> np.ndarray:
    """Run warmup + timed calls and return per-call latency array in milliseconds."""
    for _ in range(warmup):
        fn()
    if sync_cuda:
        torch.cuda.synchronize()

    latencies_ms = np.empty(runs, dtype=np.float64)
    for i in range(runs):
        if sync_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if sync_cuda:
            torch.cuda.synchronize()
        latencies_ms[i] = (time.perf_counter() - t0) * 1000.0
    return latencies_ms


def _eval_pytorch_all(
    model: torch.nn.Module,
    X_img: np.ndarray,
    X_tab: np.ndarray,
    device: torch.device,
    use_amp_fp16: bool = False,
    batch_size: int = 16,
) -> np.ndarray:
    """Compute exact Fold-5 probabilities across all N samples in PyTorch."""
    probs_all: list[np.ndarray] = []
    n = len(X_img)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            img_b = torch.from_numpy(X_img[start : start + batch_size]).to(device)
            tab_b = torch.from_numpy(X_tab[start : start + batch_size]).to(device)
            if use_amp_fp16 and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(img_b, tab_b)
            else:
                logits = model(img_b, tab_b)
            probs = torch.sigmoid(logits.float()).squeeze(-1).cpu().numpy()
            probs_all.append(probs)
    return np.concatenate(probs_all).astype(np.float64)


def _eval_ort_all(
    session: ort.InferenceSession,
    X_img: np.ndarray,
    X_tab: np.ndarray,
    batch_size: int = 16,
) -> np.ndarray:
    """Compute exact Fold-5 probabilities across all N samples in ONNX Runtime."""
    probs_all: list[np.ndarray] = []
    n = len(X_img)
    for start in range(0, n, batch_size):
        out = session.run(
            ["logit"],
            {
                "image": X_img[start : start + batch_size],
                "tabular": X_tab[start : start + batch_size],
            },
        )[0]
        probs_all.append(_sigmoid_np(out).reshape(-1))
    return np.concatenate(probs_all).astype(np.float64)


def _create_ort_session(onnx_path: Path, prefer_cuda: bool = False) -> tuple[ort.InferenceSession, str]:
    """Create an ORT InferenceSession and return (session, active_provider_name)."""
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    avail = ort.get_available_providers()
    if prefer_cuda and "CUDAExecutionProvider" in avail:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
    active_provider = session.get_providers()[0]
    return session, active_provider


def run_benchmark(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Benchmark all 6 PyTorch + ONNX variants on Fold-5 out-of-sample test data."""
    print("=== OptionEdge Phase 5: Inference Precision vs Latency Benchmark ===")
    X_img, X_tab, meta_df = load_fold5_test_tensors(n_limit=None)
    y_true = meta_df["target_1d"].to_numpy(dtype=np.int64)
    assert len(meta_df) == 140, f"Expected 140 Fold-5 test days, got {len(meta_df)}"

    d_start = pd.to_datetime(meta_df["date"]).min().strftime("%Y-%m-%d")
    d_end = pd.to_datetime(meta_df["date"]).max().strftime("%Y-%m-%d")
    print(f"Evaluation set: Fold 5 test ({len(meta_df)} days: {d_start} to {d_end})")
    print(f"ORT available providers: {ort.get_available_providers()}")
    print(f"Timing protocol: {WARMUP_RUNS} warmup + {TIMED_RUNS} timed runs @ B=1 and B=16\n")

    img_b1_np = np.ascontiguousarray(X_img[:1])
    tab_b1_np = np.ascontiguousarray(X_tab[:1])
    img_b16_np = np.ascontiguousarray(X_img[:16])
    tab_b16_np = np.ascontiguousarray(X_tab[:16])

    pt_size_mb = CKPT_PATH.stat().st_size / (1024.0**2)
    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "None"

    benchmark_rows: list[dict[str, Any]] = []
    pred_table = meta_df[["date", "row_idx", "regime_vol", "regime_trend", "fwd_ret_1d", "target_1d"]].copy()

    # --- 1. PyTorch FP32 CPU (reference baseline) ---
    pt_cpu_model, _ = load_pytorch_fusion_model(CKPT_PATH, device="cpu", disable_fused_attn=False)
    img_b1_cpu = torch.from_numpy(img_b1_np)
    tab_b1_cpu = torch.from_numpy(tab_b1_np)
    img_b16_cpu = torch.from_numpy(img_b16_np)
    tab_b16_cpu = torch.from_numpy(tab_b16_np)

    def _run_pt_cpu_b1():
        with torch.no_grad():
            return pt_cpu_model(img_b1_cpu, tab_b1_cpu)

    def _run_pt_cpu_b16():
        with torch.no_grad():
            return pt_cpu_model(img_b16_cpu, tab_b16_cpu)

    lat_pt_cpu_b1 = _time_callable(_run_pt_cpu_b1, sync_cuda=False)
    lat_pt_cpu_b16 = _time_callable(_run_pt_cpu_b16, sync_cuda=False)
    probs_pt_cpu = _eval_pytorch_all(pt_cpu_model, X_img, X_tab, torch.device("cpu"), use_amp_fp16=False)
    pred_table["prob_pytorch_fp32_cpu"] = probs_pt_cpu
    pt_cpu_b1_mean = float(lat_pt_cpu_b1.mean())

    def _add_row(
        variant: str,
        device_provider: str,
        precision: str,
        size_mb: float,
        lat_b1: np.ndarray,
        lat_b16: np.ndarray,
        probs: np.ndarray,
    ) -> None:
        m = compute_classification_metrics(y_true, probs)
        max_diff = float(np.max(np.abs(probs - probs_pt_cpu)))
        b1_mean = float(lat_b1.mean())
        b1_p50 = float(np.percentile(lat_b1, 50))
        b1_p95 = float(np.percentile(lat_b1, 95))
        b16_per_sample = float(lat_b16.mean()) / 16.0
        row = {
            "variant": variant,
            "device_provider": device_provider,
            "precision": precision,
            "model_size_mb": round(size_mb, 3),
            "size_reduction_x": round(pt_size_mb / max(size_mb, 1e-6), 2),
            "b1_mean_ms": round(b1_mean, 3),
            "b1_p50_ms": round(b1_p50, 3),
            "b1_p95_ms": round(b1_p95, 3),
            "b1_throughput_sps": round(1000.0 / max(b1_mean, 1e-6), 2),
            "b16_mean_ms_per_sample": round(b16_per_sample, 3),
            "speedup_vs_pt_cpu": round(pt_cpu_b1_mean / max(b1_mean, 1e-6), 2),
            "max_abs_prob_diff": max_diff,
            "fold5_accuracy": round(m["accuracy"], 4),
            "fold5_f1": round(m["f1"], 4),
            "fold5_mcc": round(m["mcc"], 4),
            "fold5_roc_auc": round(m["roc_auc"], 4),
            "fold5_brier": round(m["brier_score"], 4),
            "fold5_ece": round(m["ece"], 4),
        }
        benchmark_rows.append(row)
        print(
            f"  {variant:18s} | {device_provider:28s} | {size_mb:5.2f} MB | "
            f"B1={b1_mean:6.2f}ms (p95={b1_p95:6.2f}ms) | B16/s={b16_per_sample:5.2f}ms | "
            f"speedup={row['speedup_vs_pt_cpu']:5.2f}x | max_diff={max_diff:.2e} | "
            f"Acc={m['accuracy']:.4f} AUC={m['roc_auc']:.4f}"
        )

    _add_row(
        "pytorch_fp32_cpu",
        "PyTorch CPU",
        "FP32",
        pt_size_mb,
        lat_pt_cpu_b1,
        lat_pt_cpu_b16,
        probs_pt_cpu,
    )

    # --- 2 & 3. PyTorch CUDA FP32 & PyTorch CUDA AMP FP16 ---
    if has_cuda:
        cuda_dev = torch.device("cuda")
        pt_cuda_model, _ = load_pytorch_fusion_model(CKPT_PATH, device=cuda_dev, disable_fused_attn=False)
        img_b1_gpu = torch.from_numpy(img_b1_np).to(cuda_dev)
        tab_b1_gpu = torch.from_numpy(tab_b1_np).to(cuda_dev)
        img_b16_gpu = torch.from_numpy(img_b16_np).to(cuda_dev)
        tab_b16_gpu = torch.from_numpy(tab_b16_np).to(cuda_dev)

        def _run_pt_gpu_fp32_b1():
            with torch.no_grad():
                return pt_cuda_model(img_b1_gpu, tab_b1_gpu)

        def _run_pt_gpu_fp32_b16():
            with torch.no_grad():
                return pt_cuda_model(img_b16_gpu, tab_b16_gpu)

        lat_gpu_fp32_b1 = _time_callable(_run_pt_gpu_fp32_b1, sync_cuda=True)
        lat_gpu_fp32_b16 = _time_callable(_run_pt_gpu_fp32_b16, sync_cuda=True)
        probs_gpu_fp32 = _eval_pytorch_all(pt_cuda_model, X_img, X_tab, cuda_dev, use_amp_fp16=False)
        pred_table["prob_pytorch_fp32_cuda"] = probs_gpu_fp32
        _add_row(
            "pytorch_fp32_cuda",
            f"PyTorch CUDA ({gpu_name})",
            "FP32",
            pt_size_mb,
            lat_gpu_fp32_b1,
            lat_gpu_fp32_b16,
            probs_gpu_fp32,
        )

        def _run_pt_gpu_fp16_b1():
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                return pt_cuda_model(img_b1_gpu, tab_b1_gpu)

        def _run_pt_gpu_fp16_b16():
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                return pt_cuda_model(img_b16_gpu, tab_b16_gpu)

        lat_gpu_fp16_b1 = _time_callable(_run_pt_gpu_fp16_b1, sync_cuda=True)
        lat_gpu_fp16_b16 = _time_callable(_run_pt_gpu_fp16_b16, sync_cuda=True)
        probs_gpu_fp16 = _eval_pytorch_all(pt_cuda_model, X_img, X_tab, cuda_dev, use_amp_fp16=True)
        pred_table["prob_pytorch_fp16_cuda"] = probs_gpu_fp16
        _add_row(
            "pytorch_fp16_cuda",
            f"PyTorch CUDA AMP ({gpu_name})",
            "FP16",
            pt_size_mb,
            lat_gpu_fp16_b1,
            lat_gpu_fp16_b16,
            probs_gpu_fp16,
        )
        del pt_cuda_model
        torch.cuda.empty_cache()

    # --- 4, 5, 6. ONNX Runtime FP32, FP16, INT8 ---
    onnx_specs = [
        ("onnx_fp32", ARTIFACTS_DIR / "option_edge_fp32.onnx", "FP32", True),
        ("onnx_fp16", ARTIFACTS_DIR / "option_edge_fp16.onnx", "FP16", True),
        ("onnx_int8", ARTIFACTS_DIR / "option_edge_int8.onnx", "INT8", False),
    ]

    active_ort_provider = "CPUExecutionProvider"
    for variant, onnx_path, precision, prefer_cuda in onnx_specs:
        sess, provider = _create_ort_session(onnx_path, prefer_cuda=prefer_cuda)
        active_ort_provider = provider
        size_mb = onnx_path.stat().st_size / (1024.0**2)

        def _run_ort_b1(s=sess):
            return s.run(["logit"], {"image": img_b1_np, "tabular": tab_b1_np})

        def _run_ort_b16(s=sess):
            return s.run(["logit"], {"image": img_b16_np, "tabular": tab_b16_np})

        lat_b1 = _time_callable(_run_ort_b1, sync_cuda=False)
        lat_b16 = _time_callable(_run_ort_b16, sync_cuda=False)
        probs = _eval_ort_all(sess, X_img, X_tab)
        pred_table[f"prob_{variant}"] = probs

        provider_label = f"ORT {provider}"
        if variant == "onnx_fp16" and provider == "CPUExecutionProvider":
            provider_label = "ORT CPUExecutionProvider (FP16 fallback)"

        _add_row(
            variant,
            provider_label,
            precision,
            size_mb,
            lat_b1,
            lat_b16,
            probs,
        )

    bench_df = pd.DataFrame(benchmark_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bench_csv = RESULTS_DIR / "inference_benchmark.csv"
    bench_df.to_csv(bench_csv, index=False)

    pred_parquet = RESULTS_DIR / "fold5_quantized_predictions.parquet"
    pred_table.to_parquet(pred_parquet, index=False)

    # Check exact directional decision agreement between PyTorch FP32 and ONNX INT8
    fp32_dir = (pred_table["prob_pytorch_fp32_cpu"] >= 0.5).astype(int)
    int8_dir = (pred_table["prob_onnx_int8"] >= 0.5).astype(int)
    dir_agree = float((fp32_dir == int8_dir).mean() * 100.0)

    # Log Phase 5 benchmark summary into SQLite
    int8_row = bench_df[bench_df["variant"] == "onnx_int8"].iloc[0]
    log_id = log_phase5_benchmark(
        checkpoint_path=CKPT_PATH,
        eval_samples=len(meta_df),
        eval_date_start=d_start,
        eval_date_end=d_end,
        ort_provider=active_ort_provider,
        pt_cpu_b1_ms=pt_cpu_b1_mean,
        onnx_int8_b1_ms=float(int8_row["b1_mean_ms"]),
        int8_speedup_vs_pt_cpu=float(int8_row["speedup_vs_pt_cpu"]),
        int8_size_mb=float(int8_row["model_size_mb"]),
        int8_size_reduction_x=float(int8_row["size_reduction_x"]),
        int8_max_prob_diff=float(int8_row["max_abs_prob_diff"]),
        benchmark_rows=bench_df.to_dict(orient="records"),
        db_path=db_path,
    )

    print("\n=== Phase 5 Benchmark Summary ===")
    print(f"Saved benchmark CSV      : {bench_csv}")
    print(f"Saved Fold-5 predictions : {pred_parquet}")
    print(f"FP32 vs INT8 sign agree  : {dir_agree:.2f}% ({int((fp32_dir == int8_dir).sum())}/{len(meta_df)})")
    print(f"SQLite phase5 log id     : {log_id} ({db_path})")
    if active_ort_provider == "CPUExecutionProvider":
        print(
            "Note: Installed onnxruntime wheel provides CPUExecutionProvider only. "
            "ONNX FP16 delivers ~2x storage compression, while CPU hardware does not natively "
            "accelerate FP16 ops (so ORT casts FP16 ops on CPU). Compare PyTorch CPU vs ONNX CPU "
            "for apples-to-apples CPU speedups, and PyTorch CUDA FP32/FP16 for GTX 1650 GPU timings."
        )

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 240)
    print("\n--- results/inference_benchmark.csv ---")
    print(bench_df.to_string(index=False))

    return bench_df


if __name__ == "__main__":
    run_benchmark()
