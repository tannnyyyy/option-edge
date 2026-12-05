"""Step A2 (Part 4): BANKNIFTY ONNX FP32/FP16/INT8 Export, Solo Benchmark & Cross-Index Master Summary.

1. Exports `models/checkpoints/banknifty/multimodal_fusion_final.pt` to:
     - `inference_opt/artifacts/banknifty/option_edge_fp32.onnx`
     - `inference_opt/artifacts/banknifty/option_edge_fp16.onnx`
     - `inference_opt/artifacts/banknifty/option_edge_int8.onnx`
   Validates every ONNX graph with `onnx.checker.check_model()`.
2. Benchmarks PyTorch CPU/CUDA (FP32/FP16) vs ONNX FP32/FP16/INT8 solo on all 140
   Fold-5 BANKNIFTY unseen test days -> `results/banknifty/inference_benchmark.csv`
   and `results/banknifty/fold5_quantized_predictions.parquet`.
3. Verifies `OptionEdgePredictor` loads BANKNIFTY INT8 cleanly and scores `2026-11-25`.
4. Builds `results/cross_index_summary.csv` uniting NIFTY 50 vs BANKNIFTY side-by-side.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference_opt.export_and_quantize import (  # noqa: E402
    _sigmoid_np,
    convert_to_fp16_onnx,
    export_fp32_onnx,
    load_pytorch_fusion_model,
    quantize_to_int8_onnx,
)
from inference_opt.predictor import OptionEdgePredictor  # noqa: E402
from models.multimodal_architectures import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from models.walk_forward import compute_classification_metrics, load_walk_forward_splits  # noqa: E402

BN_CKPT = PROJECT_ROOT / "models" / "checkpoints" / "banknifty" / "multimodal_fusion_final.pt"
BN_SCALER = PROJECT_ROOT / "models" / "checkpoints" / "banknifty" / "fusion_scaler_v3.joblib"
BN_DATASET = PROJECT_ROOT / "features" / "banknifty_dataset.parquet"
BN_CONFIG = PROJECT_ROOT / "features" / "banknifty_feature_config.json"
SPLITS_PATH = PROJECT_ROOT / "results" / "walk_forward_splits.json"
BN_ONNX_DIR = PROJECT_ROOT / "inference_opt" / "artifacts" / "banknifty"
BN_RESULTS_DIR = PROJECT_ROOT / "results" / "banknifty"
NIFTY_RESULTS_DIR = PROJECT_ROOT / "results"


def _load_bn_fold5_tensors() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    ckpt = torch.load(BN_CKPT, map_location="cpu", weights_only=False)
    feature_cols = list(ckpt["feature_cols"])
    chart_dir_rel = str(ckpt["chart_dir"])

    df = pd.read_parquet(BN_DATASET).sort_values("date", ascending=True).reset_index(drop=True)
    folds = load_walk_forward_splits(SPLITS_PATH)
    fold5 = folds[-1]
    te_idx = fold5.test_idx
    scaler = joblib.load(BN_SCALER)

    X_tab = scaler.transform(df.loc[te_idx, feature_cols].to_numpy(dtype=np.float64)).astype(np.float32)
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)

    imgs = []
    for _, row in df.loc[te_idx].iterrows():
        dt_str = pd.to_datetime(row["date"]).strftime("%Y-%m-%d")
        p = PROJECT_ROOT / chart_dir_rel / f"{dt_str}.png"
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        imgs.append((np.transpose(arr, (2, 0, 1)) - mean) / std)
    X_img = np.stack(imgs, axis=0).astype(np.float32)

    meta = df.loc[te_idx, ["date", "regime_vol", "regime_trend", "fwd_ret_1d", "target_1d"]].copy()
    meta["row_idx"] = te_idx
    return X_img, X_tab, meta.reset_index(drop=True)


def _time_fn(fn, n_warmup: int = 10, n_iters: int = 40, sync_cuda: bool = False) -> tuple[float, float, float]:
    for _ in range(n_warmup):
        fn()
    if sync_cuda:
        torch.cuda.synchronize()
    times = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        fn()
        if sync_cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    return float(arr.mean()), float(np.median(arr)), float(np.percentile(arr, 95))


def export_and_benchmark_banknifty() -> pd.DataFrame:
    """Export FP32/FP16/INT8 ONNX for BANKNIFTY and benchmark solo on Fold-5 test set."""
    print("=== Step A2 (4/4): BANKNIFTY ONNX FP32/FP16/INT8 Export & Solo Benchmark ===")
    BN_ONNX_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = BN_ONNX_DIR / "option_edge_fp32.onnx"
    fp16_path = BN_ONNX_DIR / "option_edge_fp16.onnx"
    int8_path = BN_ONNX_DIR / "option_edge_int8.onnx"

    export_model, _ = load_pytorch_fusion_model(BN_CKPT, device="cpu", disable_fused_attn=True)
    export_fp32_onnx(export_model, fp32_path)
    convert_to_fp16_onnx(fp32_path, fp16_path)
    quantize_to_int8_onnx(fp32_path, int8_path)

    X_img, X_tab, meta = _load_bn_fold5_tensors()
    y_f5 = meta["target_1d"].to_numpy(dtype=np.int64)
    b1_img = np.ascontiguousarray(X_img[:1])
    b1_tab = np.ascontiguousarray(X_tab[:1])
    b16_img = np.ascontiguousarray(X_img[:16])
    b16_tab = np.ascontiguousarray(X_tab[:16])

    pt_size_mb = BN_CKPT.stat().st_size / (1024.0 ** 2)
    fp32_size_mb = fp32_path.stat().st_size / (1024.0 ** 2)
    fp16_size_mb = fp16_path.stat().st_size / (1024.0 ** 2)
    int8_size_mb = int8_path.stat().st_size / (1024.0 ** 2)

    probs_map: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []

    # 1. PyTorch FP32 CPU
    pt_cpu, _ = load_pytorch_fusion_model(BN_CKPT, device="cpu", disable_fused_attn=False)
    with torch.no_grad():
        logits_cpu = pt_cpu(torch.from_numpy(X_img), torch.from_numpy(X_tab)).squeeze(1).numpy()
    probs_ref = _sigmoid_np(logits_cpu)
    probs_map["pytorch_fp32_cpu"] = probs_ref

    b1_t_img, b1_t_tab = torch.from_numpy(b1_img), torch.from_numpy(b1_tab)
    b16_t_img, b16_t_tab = torch.from_numpy(b16_img), torch.from_numpy(b16_tab)
    with torch.no_grad():
        pt_cpu_b1, pt_cpu_p50, pt_cpu_p95 = _time_fn(lambda: pt_cpu(b1_t_img, b1_t_tab))
        pt_cpu_b16, _, _ = _time_fn(lambda: pt_cpu(b16_t_img, b16_t_tab), n_warmup=5, n_iters=15)

    def _add_row(variant, provider, prec, sz_mb, b1_m, b1_50, b1_95, b16_m, probs):
        cm = compute_classification_metrics(y_f5, probs)
        rows.append(
            {
                "variant": variant,
                "device_provider": provider,
                "precision": prec,
                "model_size_mb": round(sz_mb, 3),
                "size_reduction_x": round(pt_size_mb / max(sz_mb, 1e-6), 2),
                "b1_mean_ms": round(b1_m, 3),
                "b1_p50_ms": round(b1_50, 3),
                "b1_p95_ms": round(b1_95, 3),
                "b1_throughput_sps": round(1000.0 / max(b1_m, 1e-6), 2),
                "b16_mean_ms_per_sample": round(b16_m / 16.0, 3),
                "speedup_vs_pt_cpu": round(pt_cpu_b1 / max(b1_m, 1e-6), 2),
                "max_abs_prob_diff": float(np.max(np.abs(probs - probs_ref))),
                "fold5_accuracy": round(cm["accuracy"], 4),
                "fold5_f1": round(cm["f1"], 4),
                "fold5_mcc": round(cm["mcc"], 4),
                "fold5_roc_auc": round(cm["roc_auc"], 4),
                "fold5_brier": round(cm["brier_score"], 4),
                "fold5_ece": round(cm["ece"], 4),
            }
        )

    _add_row("pytorch_fp32_cpu", "PyTorch CPU", "FP32", pt_size_mb, pt_cpu_b1, pt_cpu_p50, pt_cpu_p95, pt_cpu_b16, probs_ref)

    # 2 & 3. PyTorch CUDA FP32 & FP16 (GTX 1650)
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        pt_gpu, _ = load_pytorch_fusion_model(BN_CKPT, device="cuda", disable_fused_attn=False)
        X_img_g = torch.from_numpy(X_img).cuda()
        X_tab_g = torch.from_numpy(X_tab).cuda()
        b1_ig, b1_tg = torch.from_numpy(b1_img).cuda(), torch.from_numpy(b1_tab).cuda()
        b16_ig, b16_tg = torch.from_numpy(b16_img).cuda(), torch.from_numpy(b16_tab).cuda()

        with torch.no_grad():
            p_g32 = _sigmoid_np(pt_gpu(X_img_g, X_tab_g).squeeze(1).cpu().numpy())
            m32, p50_32, p95_32 = _time_fn(lambda: pt_gpu(b1_ig, b1_tg), sync_cuda=True)
            m16_32, _, _ = _time_fn(lambda: pt_gpu(b16_ig, b16_tg), n_warmup=5, n_iters=15, sync_cuda=True)
        probs_map["pytorch_fp32_cuda"] = p_g32
        _add_row("pytorch_fp32_cuda", f"PyTorch CUDA ({gpu_name})", "FP32", pt_size_mb, m32, p50_32, p95_32, m16_32, p_g32)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            p_g16 = _sigmoid_np(pt_gpu(X_img_g, X_tab_g).squeeze(1).float().cpu().numpy())
            m16, p50_16, p95_16 = _time_fn(lambda: pt_gpu(b1_ig, b1_tg), sync_cuda=True)
            m16_16, _, _ = _time_fn(lambda: pt_gpu(b16_ig, b16_tg), n_warmup=5, n_iters=15, sync_cuda=True)
        probs_map["pytorch_fp16_cuda"] = p_g16
        _add_row("pytorch_fp16_cuda", f"PyTorch CUDA AMP ({gpu_name})", "FP16", pt_size_mb, m16, p50_16, p95_16, m16_16, p_g16)
        torch.cuda.empty_cache()

    # 4, 5, 6. ONNX Runtime FP32 / FP16 / INT8 CPU
    for variant, path, prec, sz_mb, prov in [
        ("onnx_fp32", fp32_path, "FP32", fp32_size_mb, "ORT CPUExecutionProvider"),
        ("onnx_fp16", fp16_path, "FP16", fp16_size_mb, "ORT CPUExecutionProvider (FP16 fallback)"),
        ("onnx_int8", int8_path, "INT8", int8_size_mb, "ORT CPUExecutionProvider"),
    ]:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        logits = sess.run(["logit"], {"image": X_img, "tabular": X_tab})[0].reshape(-1)
        probs = _sigmoid_np(logits)
        probs_map[variant] = probs
        b1_m, b1_50, b1_95 = _time_fn(lambda: sess.run(["logit"], {"image": b1_img, "tabular": b1_tab}))
        b16_m, _, _ = _time_fn(lambda: sess.run(["logit"], {"image": b16_img, "tabular": b16_tab}), n_warmup=5, n_iters=15)
        _add_row(variant, prov, prec, sz_mb, b1_m, b1_50, b1_95, b16_m, probs)

    bench_df = pd.DataFrame(rows)
    bench_df.to_csv(BN_RESULTS_DIR / "inference_benchmark.csv", index=False)

    q_df = meta.copy()
    for k, arr in probs_map.items():
        q_df[f"prob_{k}"] = arr
    q_df.to_parquet(BN_RESULTS_DIR / "fold5_quantized_predictions.parquet", index=False)

    # Verify OptionEdgePredictor live on BANKNIFTY 2026-11-25
    predictor = OptionEdgePredictor(
        model_path=int8_path,
        scaler_path=BN_SCALER,
        feature_config_path=BN_CONFIG,
    )
    ds = pd.read_parquet(BN_DATASET)
    ds["date"] = pd.to_datetime(ds["date"])
    row = ds[ds["date"] == pd.Timestamp("2026-11-25")].iloc[0]
    feats = {c: float(row[c]) for c in predictor.feature_cols}
    _ = predictor.predict_single(f"{predictor.default_chart_dir}/2026-11-25.png", feats)
    live_out = predictor.predict_single(f"{predictor.default_chart_dir}/2026-11-25.png", feats)

    print("\n--- BANKNIFTY ONNX Benchmark Summary ---")
    print(
        bench_df[
            ["variant", "model_size_mb", "size_reduction_x", "b1_mean_ms", "speedup_vs_pt_cpu", "fold5_accuracy", "fold5_f1", "fold5_mcc"]
        ].to_string(index=False)
    )
    print(f"OptionEdgePredictor BANKNIFTY live test (2026-11-25): {live_out}")
    return bench_df


def build_cross_index_summary() -> pd.DataFrame:
    """Build clean side-by-side NIFTY 50 vs BANKNIFTY master table -> results/cross_index_summary.csv."""
    bn_val = json.loads((BN_RESULTS_DIR / "data_validation_report.json").read_text(encoding="utf-8"))

    nf_ab = pd.read_csv(NIFTY_RESULTS_DIR / "ablation_metrics.csv")
    bn_ab = pd.read_csv(BN_RESULTS_DIR / "ablation_metrics.csv")

    nf_tr = pd.read_csv(NIFTY_RESULTS_DIR / "trend_regime_metrics.csv")
    bn_tr = pd.read_csv(BN_RESULTS_DIR / "trend_regime_metrics.csv")

    nf_st = pd.read_csv(NIFTY_RESULTS_DIR / "statistical_tests.csv")
    bn_st = pd.read_csv(BN_RESULTS_DIR / "statistical_tests.csv")

    nf_br = pd.read_csv(NIFTY_RESULTS_DIR / "breakout_metrics.csv")
    bn_br = pd.read_csv(BN_RESULTS_DIR / "breakout_metrics.csv")

    nf_bt = pd.read_csv(NIFTY_RESULTS_DIR / "backtest_summary.csv")
    bn_bt = pd.read_csv(BN_RESULTS_DIR / "backtest_summary.csv")

    nf_inf = pd.read_csv(NIFTY_RESULTS_DIR / "inference_benchmark.csv")
    bn_inf = pd.read_csv(BN_RESULTS_DIR / "inference_benchmark.csv")

    def _get(df: pd.DataFrame, col: str, val: str, target: str) -> float:
        return float(df.loc[df[col] == val, target].iloc[0])

    nf_tr_p = float(nf_st.loc[(nf_st["test_name"] == "Exact McNemar") & (nf_st["comparison"] == "trend_fusion_v3 vs persistence_baseline"), "p_value"].iloc[0])
    bn_tr_p = float(bn_st.loc[(bn_st["test_name"] == "Exact McNemar") & (bn_st["comparison"] == "trend_fusion_v3 vs persistence_baseline"), "p_value"].iloc[0])

    nf_br_acc = float(nf_br.loc[nf_br["subset"].str.startswith("Significant Swings"), "accuracy"].iloc[0]) * 100.0
    bn_br_acc = float(bn_br.loc[bn_br["subset"].str.startswith("Significant Swings"), "accuracy"].iloc[0]) * 100.0

    rows = [
        ("Data & Options Quality", "Solved Contract-Days (2021–2026)", "2,078,348 (liquid)", f"{bn_val['coverage']['total_contract_days']:,} ({bn_val['coverage']['liquid_rows']:,} liq)"),
        ("Data & Options Quality", "Liquid Contract Share (%)", "57.20%", f"{bn_val['coverage']['liquid_pct']:.2f}%"),
        ("Data & Options Quality", "Put-Call Parity Forward Error (Median)", "1.75 bp", f"{bn_val['forward_parity_vs_future']['abs_err_median_bp']:.2f} bp"),
        ("Data & Options Quality", "ATM 30d IV vs. India VIX Corr (r)", "0.9728", f"{bn_val['atm_iv_vs_india_vix']['pearson_corr']:.4f}"),
        ("Task A · 1-Day Direction", "Late-Fusion v4 ROC-AUC (700 OOF)", f"{_get(nf_ab, 'model', 'option_edge_late_fusion_v4', 'roc_auc'):.4f}", f"{_get(bn_ab, 'model', 'option_edge_late_fusion_v4', 'roc_auc'):.4f}"),
        ("Task A · 1-Day Direction", "Late-Fusion v4 Brier Score", f"{_get(nf_ab, 'model', 'option_edge_late_fusion_v4', 'brier_score'):.4f}", f"{_get(bn_ab, 'model', 'option_edge_late_fusion_v4', 'brier_score'):.4f}"),
        ("Task B · Weekly Trend", "Trend Fusion Accuracy (700 OOF)", f"{_get(nf_tr, 'model', 'trend_fusion_v3', 'accuracy')*100:.2f}%", f"{_get(bn_tr, 'model', 'trend_fusion_v3', 'accuracy')*100:.2f}%"),
        ("Task B · Weekly Trend", "Trend Fusion ROC-AUC", f"{_get(nf_tr, 'model', 'trend_fusion_v3', 'roc_auc'):.4f}", f"{_get(bn_tr, 'model', 'trend_fusion_v3', 'roc_auc'):.4f}"),
        ("Task B · Weekly Trend", "McNemar p-value vs. Persistence", f"{nf_tr_p:.4g}", f"{bn_tr_p:.4g}"),
        ("Task B · Weekly Trend", "Reversal Trigger F1 (vs 0.00 Pers.)", f"{_get(nf_tr, 'model', 'trend_fusion_v3', 'reversal_trigger_f1'):.4f}", f"{_get(bn_tr, 'model', 'trend_fusion_v3', 'reversal_trigger_f1'):.4f}"),
        ("Task C · 5-Day Breakouts", "Significant Swings (|ret|≥1%) Acc", f"{nf_br_acc:.2f}%", f"{bn_br_acc:.2f}%"),
        ("Real NSE Spreads (Vol-Scaled)", "Total Return (700 OOF, 15 bps/side)", f"{_get(nf_bt, 'strategy', 'real_nse_option_spread_volscaled_v4', 'total_return_pct'):+.2f}%", f"{_get(bn_bt, 'strategy', 'real_nse_option_spread_volscaled_v4', 'total_return_pct'):+.2f}%"),
        ("Real NSE Spreads (Vol-Scaled)", "Sharpe Ratio", f"{_get(nf_bt, 'strategy', 'real_nse_option_spread_volscaled_v4', 'sharpe_ratio'):.4f}", f"{_get(bn_bt, 'strategy', 'real_nse_option_spread_volscaled_v4', 'sharpe_ratio'):.4f}"),
        ("Real NSE Spreads (Vol-Scaled)", "Max Drawdown (%)", f"{_get(nf_bt, 'strategy', 'real_nse_option_spread_volscaled_v4', 'max_drawdown_pct'):.2f}%", f"{_get(bn_bt, 'strategy', 'real_nse_option_spread_volscaled_v4', 'max_drawdown_pct'):.2f}%"),
        ("Real NSE Spreads (Vol-Scaled)", "Calmar Ratio", f"{_get(nf_bt, 'strategy', 'real_nse_option_spread_volscaled_v4', 'calmar_ratio'):.4f}", f"{_get(bn_bt, 'strategy', 'real_nse_option_spread_volscaled_v4', 'calmar_ratio'):.4f}"),
        ("Index Benchmark", "Index Buy & Hold Return / Max DD", f"{_get(nf_bt, 'strategy', 'nifty_buy_and_hold', 'total_return_pct'):+.2f}% / {_get(nf_bt, 'strategy', 'nifty_buy_and_hold', 'max_drawdown_pct'):.2f}%", f"{_get(bn_bt, 'strategy', 'banknifty_buy_and_hold', 'total_return_pct'):+.2f}% / {_get(bn_bt, 'strategy', 'banknifty_buy_and_hold', 'max_drawdown_pct'):.2f}%"),
        ("ONNX INT8 Deployment", "Model Size (MiB)", f"{_get(nf_inf, 'variant', 'onnx_int8', 'model_size_mb'):.2f} MiB", f"{_get(bn_inf, 'variant', 'onnx_int8', 'model_size_mb'):.2f} MiB"),
        ("ONNX INT8 Deployment", "CPU Speedup vs. PyTorch FP32", f"{_get(nf_inf, 'variant', 'onnx_int8', 'speedup_vs_pt_cpu'):.2f}×", f"{_get(bn_inf, 'variant', 'onnx_int8', 'speedup_vs_pt_cpu'):.2f}×"),
        ("ONNX INT8 Deployment", "Fold-5 OOF F1 Score", f"{_get(nf_inf, 'variant', 'onnx_int8', 'fold5_f1'):.4f}", f"{_get(bn_inf, 'variant', 'onnx_int8', 'fold5_f1'):.4f}"),
    ]

    out_df = pd.DataFrame(rows, columns=["Category", "Metric", "NIFTY 50", "BANKNIFTY"])
    out_path = NIFTY_RESULTS_DIR / "cross_index_summary.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\n=== Cross-Index Master Summary Saved: {out_path} ===")
    print(out_df.to_string(index=False))
    return out_df


def run() -> None:
    export_and_benchmark_banknifty()
    build_cross_index_summary()


if __name__ == "__main__":
    run()
