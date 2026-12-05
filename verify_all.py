"""OptionEdge Single-Command Project Verification & Health Audit (`verify_all.py`).

Checks:
  1. Presence & non-empty integrity of all NIFTY 50 & BANKNIFTY datasets, checkpoints,
     ONNX FP32/FP16/INT8 artifacts, stress/crash audits, and `paper_assets/` figures/tables.
  2. Live SQLite (`option_edge.db`) table health across both NIFTY 50 and BANKNIFTY tables.
  3. Live `OptionEdgePredictor` INT8 sanity inference on both NIFTY 50 and BANKNIFTY (`2026-11-25`).
  4. Executes full `pytest -v tests/test_pipeline.py` suite and exits with its exact status code.
"""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference_opt.predictor import OptionEdgePredictor  # noqa: E402

REQUIRED_FILES = [
    # NIFTY 50 core
    "data/processed/nifty_merged.parquet",
    "data/processed/macro_daily.parquet",
    "features/dataset.parquet",
    "features/feature_config.json",
    "features/hog_features.npy",
    "features/vit_embeddings.npy",
    "models/checkpoints/multimodal_fusion_final.pt",
    "models/checkpoints/fusion_scaler_v3.joblib",
    "inference_opt/artifacts/option_edge_fp32.onnx",
    "inference_opt/artifacts/option_edge_fp16.onnx",
    "inference_opt/artifacts/option_edge_int8.onnx",
    "results/multimodal_oof_predictions.parquet",
    "results/backtest_summary.csv",
    "results/backtest_equity_curves.parquet",
    "results/real_option_trades.csv",
    "results/real_option_trades_volscaled.csv",
    "results/fold5_shap_values.parquet",
    "results/shap_global_importance.csv",
    "results/statistical_tests.csv",
    "results/inference_benchmark.csv",
    # BANKNIFTY core
    "data/processed/banknifty_merged.parquet",
    "features/banknifty_dataset.parquet",
    "features/banknifty_feature_config.json",
    "features/banknifty_hog_features.npy",
    "features/banknifty_vit_embeddings.npy",
    "models/checkpoints/banknifty/multimodal_fusion_final.pt",
    "models/checkpoints/banknifty/fusion_scaler_v3.joblib",
    "inference_opt/artifacts/banknifty/option_edge_fp32.onnx",
    "inference_opt/artifacts/banknifty/option_edge_fp16.onnx",
    "inference_opt/artifacts/banknifty/option_edge_int8.onnx",
    "results/banknifty/data_validation_report.json",
    "results/banknifty/multimodal_oof_predictions.parquet",
    "results/banknifty/backtest_summary.csv",
    "results/banknifty/backtest_equity_curves.parquet",
    "results/banknifty/real_option_trades.csv",
    "results/banknifty/real_option_trades_volscaled.csv",
    "results/banknifty/fold5_shap_values.parquet",
    "results/banknifty/statistical_tests.csv",
    "results/banknifty/inference_benchmark.csv",
    # Cross-index & Sprint B
    "results/cross_index_summary.csv",
    "results/stress_test_grid.csv",
    "results/crash_window_audit.csv",
    # Publication assets (7 PNG + 7 PDF + 5 LaTeX tables)
    "paper_assets/figures/fig1_iv_smile_cross_index.png",
    "paper_assets/figures/fig1_iv_smile_cross_index.pdf",
    "paper_assets/figures/fig2_walk_forward_leakage.png",
    "paper_assets/figures/fig2_walk_forward_leakage.pdf",
    "paper_assets/figures/fig3_modality_weights_and_shap.png",
    "paper_assets/figures/fig3_modality_weights_and_shap.pdf",
    "paper_assets/figures/fig4_trend_and_ablation.png",
    "paper_assets/figures/fig4_trend_and_ablation.pdf",
    "paper_assets/figures/fig5_equity_drawdown_crash.png",
    "paper_assets/figures/fig5_equity_drawdown_crash.pdf",
    "paper_assets/figures/fig6_stress_plateau_heatmap.png",
    "paper_assets/figures/fig6_stress_plateau_heatmap.pdf",
    "paper_assets/figures/fig7_onnx_pareto_frontier.png",
    "paper_assets/figures/fig7_onnx_pareto_frontier.pdf",
    "paper_assets/tables/table1_cross_index_summary.tex",
    "paper_assets/tables/table2_modality_ablation.tex",
    "paper_assets/tables/table3_statistical_significance.tex",
    "paper_assets/tables/table4_backtest_and_crashes.tex",
    "paper_assets/tables/table5_onnx_benchmark.tex",
]

REQUIRED_DB_TABLES = [
    "dataset_metadata",
    "backtest_results",
    "real_option_trades",
    "phase7_stat_tests",
    "banknifty_validation_reports",
    "banknifty_backtest_results",
    "banknifty_real_option_trades",
]


def main() -> int:
    print("=" * 72)
    print("  OptionEdge — Complete End-to-End Health & Artifact Verification")
    print("=" * 72)

    # 1. File integrity check
    missing = []
    empty = []
    for rel in REQUIRED_FILES:
        p = PROJECT_ROOT / rel
        if not p.exists():
            missing.append(rel)
        elif p.stat().st_size == 0:
            empty.append(rel)

    print(f"\n[1/4] Artifact Integrity : {len(REQUIRED_FILES) - len(missing) - len(empty)}/{len(REQUIRED_FILES)} verified non-empty")
    if missing:
        print(f"  MISSING: {missing}")
    if empty:
        print(f"  EMPTY  : {empty}")

    # 2. SQLite database health
    db_path = PROJECT_ROOT / "option_edge.db"
    db_ok = db_path.exists()
    db_counts: dict[str, int] = {}
    if db_ok:
        with sqlite3.connect(str(db_path)) as conn:
            for tbl in REQUIRED_DB_TABLES:
                cnt = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
                db_counts[tbl] = cnt
                if cnt <= 0:
                    db_ok = False
    print(f"\n[2/4] SQLite DB Health   : {'OK' if db_ok else 'FAIL'} ({db_path.name})")
    for tbl, cnt in db_counts.items():
        print(f"  {tbl:30s}: {cnt:,} rows")

    # 3. Live ONNX INT8 Sanity Inference (NIFTY 50 & BANKNIFTY)
    print("\n[3/4] ONNX INT8 Live Sanity Inference (Sample 2026-11-25):")
    onnx_ok = True
    for label, m_p, sc_p, cfg_p, ds_p, ch_p in [
        (
            "NIFTY 50 ",
            "inference_opt/artifacts/option_edge_int8.onnx",
            "models/checkpoints/fusion_scaler_v3.joblib",
            "features/feature_config.json",
            "features/dataset.parquet",
            "charts/w30_plain/2026-11-25.png",
        ),
        (
            "BANKNIFTY",
            "inference_opt/artifacts/banknifty/option_edge_int8.onnx",
            "models/checkpoints/banknifty/fusion_scaler_v3.joblib",
            "features/banknifty_feature_config.json",
            "features/banknifty_dataset.parquet",
            "charts/banknifty_w30_plain/2026-11-25.png",
        ),
    ]:
        try:
            pred_eng = OptionEdgePredictor(model_path=m_p, scaler_path=sc_p, feature_config_path=cfg_p)
            ds = pd.read_parquet(PROJECT_ROOT / ds_p)
            ds["date"] = pd.to_datetime(ds["date"])
            row = ds[ds["date"] == pd.Timestamp("2026-11-25")].iloc[0]
            feats = {c: float(row[c]) for c in pred_eng.feature_cols}
            _ = pred_eng.predict_single(ch_p, feats)
            out = pred_eng.predict_single(ch_p, feats)
            print(
                f"  {label}: P(Up)={out['prob_up']:.4f} | Signal={out['signal']:8s} | "
                f"Latency={out['latency_ms']:.2f} ms | Prec={out['model_precision']}"
            )
        except Exception as exc:
            print(f"  {label}: FAIL ({exc})")
            onnx_ok = False

    # 4. Run full pytest suite
    print("\n[4/4] Running Automated Pytest Suite:")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "tests/test_pipeline.py"],
        cwd=str(PROJECT_ROOT),
    )

    all_ok = (not missing) and (not empty) and db_ok and onnx_ok and (proc.returncode == 0)
    print("\n" + "=" * 72)
    print(f"  FINAL VERIFY_ALL STATUS: {'PASS' if all_ok else 'FAIL'}")
    print("=" * 72)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
