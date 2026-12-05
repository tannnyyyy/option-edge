"""SQLite metadata and experiment tracking helper for OptionEdge."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "option_edge.db"


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Return a SQLite connection with row access by column name."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> Path:
    """Initialize the OptionEdge SQLite database schema."""
    db_path = Path(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS dataset_metadata (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                column_count INTEGER NOT NULL,
                columns_json TEXT NOT NULL,
                date_start TEXT NOT NULL,
                date_end TEXT NOT NULL,
                null_percentages_json TEXT NOT NULL,
                source_files_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS phase2_artifacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_path TEXT NOT NULL,
                feature_config_path TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                feature_count INTEGER NOT NULL,
                date_start TEXT NOT NULL,
                date_end TEXT NOT NULL,
                class_balance_json TEXT NOT NULL,
                regime_distribution_json TEXT NOT NULL,
                chart_style TEXT,
                chart_window INTEGER,
                chart_dir TEXT,
                chart_count INTEGER,
                chart_resolution TEXT,
                render_seconds REAL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS phase3_benchmarks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                target_col TEXT NOT NULL,
                n_splits INTEGER NOT NULL,
                purge_gap INTEGER NOT NULL,
                total_oof_samples INTEGER NOT NULL,
                device TEXT NOT NULL,
                wall_clock_seconds REAL NOT NULL,
                best_model_by_auc TEXT NOT NULL,
                best_roc_auc REAL NOT NULL,
                metrics_json TEXT NOT NULL,
                horizon_ablation_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS phase4_multimodal (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                target_col TEXT NOT NULL,
                n_splits INTEGER NOT NULL,
                total_oof_samples INTEGER NOT NULL,
                device TEXT NOT NULL,
                peak_vram_mb REAL NOT NULL,
                wall_clock_seconds REAL NOT NULL,
                best_model_by_auc TEXT NOT NULL,
                best_roc_auc REAL NOT NULL,
                ablation_metrics_json TEXT NOT NULL,
                chart_ablation_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS phase5_inference_benchmarks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                checkpoint_path TEXT NOT NULL,
                eval_samples INTEGER NOT NULL,
                eval_date_start TEXT NOT NULL,
                eval_date_end TEXT NOT NULL,
                ort_provider TEXT NOT NULL,
                pt_cpu_b1_ms REAL NOT NULL,
                onnx_int8_b1_ms REAL NOT NULL,
                int8_speedup_vs_pt_cpu REAL NOT NULL,
                int8_size_mb REAL NOT NULL,
                int8_size_reduction_x REAL NOT NULL,
                int8_max_prob_diff REAL NOT NULL,
                benchmark_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS backtest_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_tag TEXT NOT NULL,
                strategy TEXT NOT NULL,
                buy_ce_thresh REAL NOT NULL,
                buy_pe_thresh REAL NOT NULL,
                cost_bps REAL NOT NULL,
                date_start TEXT NOT NULL,
                date_end TEXT NOT NULL,
                n_days INTEGER NOT NULL,
                total_return_pct REAL NOT NULL,
                annualized_return_pct REAL NOT NULL,
                sharpe_ratio REAL NOT NULL,
                sortino_ratio REAL NOT NULL,
                max_drawdown_pct REAL NOT NULL,
                win_rate_pct REAL NOT NULL,
                profit_factor REAL NOT NULL,
                n_trades INTEGER NOT NULL,
                n_ce INTEGER NOT NULL,
                n_pe INTEGER NOT NULL,
                exposure_pct REAL NOT NULL,
                avg_trade_ret_bps REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS backtest_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_tag TEXT NOT NULL,
                strategy TEXT NOT NULL,
                trade_date TEXT NOT NULL,
                fold INTEGER NOT NULL,
                regime_vol TEXT NOT NULL,
                regime_trend TEXT NOT NULL,
                prob_up REAL NOT NULL,
                signal TEXT NOT NULL,
                position INTEGER NOT NULL,
                fwd_ret_1d REAL NOT NULL,
                gross_ret REAL NOT NULL,
                cost_ret REAL NOT NULL,
                net_ret REAL NOT NULL,
                cum_equity REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS real_option_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_tag TEXT NOT NULL,
                trade_id INTEGER NOT NULL,
                entry_date TEXT NOT NULL,
                exit_date TEXT NOT NULL,
                expiry_date TEXT NOT NULL,
                dte_at_entry INTEGER NOT NULL,
                spread_type TEXT NOT NULL,
                long_strike REAL NOT NULL,
                short_strike REAL NOT NULL,
                spot_at_entry REAL NOT NULL,
                spot_at_exit REAL NOT NULL,
                entry_debit REAL NOT NULL,
                exit_value REAL NOT NULL,
                max_profit_per_unit REAL NOT NULL,
                breakeven_price REAL NOT NULL,
                sleeve_weight REAL NOT NULL,
                spread_return_pct REAL NOT NULL,
                portfolio_impact_pct REAL NOT NULL,
                holding_days INTEGER NOT NULL,
                exit_reason TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS phase7_stat_tests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                test_name TEXT NOT NULL,
                comparison TEXT NOT NULL,
                metric TEXT NOT NULL,
                stat_value REAL NOT NULL,
                diff_value REAL NOT NULL,
                ci_95_low REAL NOT NULL,
                ci_95_high REAL NOT NULL,
                p_value REAL NOT NULL,
                significance_badge TEXT NOT NULL,
                interpretation TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS banknifty_validation_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                sessions INTEGER NOT NULL,
                total_contract_days INTEGER NOT NULL,
                liquid_pct REAL NOT NULL,
                iv_solved_pct REAL NOT NULL,
                fwd_err_median_bp REAL NOT NULL,
                reprice_max_err REAL NOT NULL,
                vix_corr REAL NOT NULL,
                dataset_rows INTEGER NOT NULL,
                date_start TEXT NOT NULL,
                date_end TEXT NOT NULL,
                report_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS banknifty_backtest_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mode TEXT NOT NULL,
                strategy TEXT NOT NULL,
                cost_bps REAL NOT NULL,
                total_return_pct REAL NOT NULL,
                annualized_return_pct REAL NOT NULL,
                sharpe_ratio REAL NOT NULL,
                sortino_ratio REAL NOT NULL,
                max_drawdown_pct REAL NOT NULL,
                calmar_ratio REAL NOT NULL,
                win_rate_pct REAL NOT NULL,
                profit_factor REAL NOT NULL,
                n_trades INTEGER NOT NULL,
                total_turnover REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS banknifty_real_option_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_tag TEXT NOT NULL,
                trade_id INTEGER NOT NULL,
                entry_date TEXT NOT NULL,
                exit_date TEXT NOT NULL,
                expiry_date TEXT NOT NULL,
                dte_at_entry INTEGER NOT NULL,
                spread_type TEXT NOT NULL,
                long_strike REAL NOT NULL,
                short_strike REAL NOT NULL,
                spot_at_entry REAL NOT NULL,
                spot_at_exit REAL NOT NULL,
                entry_debit REAL NOT NULL,
                exit_value REAL NOT NULL,
                max_profit_per_unit REAL NOT NULL,
                breakeven_price REAL NOT NULL,
                sleeve_weight REAL NOT NULL,
                spread_return_pct REAL NOT NULL,
                portfolio_impact_pct REAL NOT NULL,
                holding_days INTEGER NOT NULL,
                exit_reason TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
    return db_path


def log_dataset_metadata(
    *,
    dataset_name: str,
    file_path: str | Path,
    row_count: int,
    columns: list[str],
    date_start: str,
    date_end: str,
    null_percentages: dict[str, float],
    source_files: list[str],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Insert a dataset metadata record into option_edge.db and return its row id."""
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO dataset_metadata (
                dataset_name,
                file_path,
                row_count,
                column_count,
                columns_json,
                date_start,
                date_end,
                null_percentages_json,
                source_files_json,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_name,
                str(Path(file_path).resolve()),
                int(row_count),
                len(columns),
                json.dumps(columns),
                str(date_start),
                str(date_end),
                json.dumps({k: round(float(v), 4) for k, v in null_percentages.items()}),
                json.dumps(source_files),
                created_at,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def log_phase2_artifacts(
    *,
    dataset_path: str | Path,
    feature_config_path: str | Path,
    row_count: int,
    feature_count: int,
    date_start: str,
    date_end: str,
    class_balance: dict[str, Any],
    regime_distribution: dict[str, Any],
    chart_style: str | None = None,
    chart_window: int | None = None,
    chart_dir: str | Path | None = None,
    chart_count: int | None = None,
    chart_resolution: str | None = None,
    render_seconds: float | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Insert a Phase 2 feature & chart artifact summary into option_edge.db."""
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO phase2_artifacts (
                dataset_path,
                feature_config_path,
                row_count,
                feature_count,
                date_start,
                date_end,
                class_balance_json,
                regime_distribution_json,
                chart_style,
                chart_window,
                chart_dir,
                chart_count,
                chart_resolution,
                render_seconds,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(Path(dataset_path).resolve()),
                str(Path(feature_config_path).resolve()),
                int(row_count),
                int(feature_count),
                str(date_start),
                str(date_end),
                json.dumps(class_balance),
                json.dumps(regime_distribution),
                chart_style,
                int(chart_window) if chart_window is not None else None,
                str(Path(chart_dir).resolve()) if chart_dir is not None else None,
                int(chart_count) if chart_count is not None else None,
                chart_resolution,
                round(float(render_seconds), 3) if render_seconds is not None else None,
                created_at,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_latest_dataset_metadata(
    dataset_name: str, db_path: str | Path = DEFAULT_DB_PATH
) -> dict[str, Any] | None:
    """Fetch the most recent metadata record for a given dataset_name."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT *
            FROM dataset_metadata
            WHERE dataset_name = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (dataset_name,),
        ).fetchone()
    if row is None:
        return None
    record = dict(row)
    record["columns"] = json.loads(record.pop("columns_json"))
    record["null_percentages"] = json.loads(record.pop("null_percentages_json"))
    record["source_files"] = json.loads(record.pop("source_files_json"))
    return record


def get_latest_phase2_artifacts(db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    """Fetch the most recent Phase 2 feature & chart artifact record."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT *
            FROM phase2_artifacts
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()
    if row is None:
        return None
    record = dict(row)
    record["class_balance"] = json.loads(record.pop("class_balance_json"))
    record["regime_distribution"] = json.loads(record.pop("regime_distribution_json"))
    return record


def log_phase3_benchmark(
    *,
    target_col: str,
    n_splits: int,
    purge_gap: int,
    total_oof_samples: int,
    device: str,
    wall_clock_seconds: float,
    best_model_by_auc: str,
    best_roc_auc: float,
    metrics: list[dict[str, Any]],
    horizon_ablation: list[dict[str, Any]],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Insert a Phase 3 tabular benchmark summary into option_edge.db."""
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO phase3_benchmarks (
                target_col,
                n_splits,
                purge_gap,
                total_oof_samples,
                device,
                wall_clock_seconds,
                best_model_by_auc,
                best_roc_auc,
                metrics_json,
                horizon_ablation_json,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                target_col,
                int(n_splits),
                int(purge_gap),
                int(total_oof_samples),
                str(device),
                round(float(wall_clock_seconds), 3),
                str(best_model_by_auc),
                round(float(best_roc_auc), 6),
                json.dumps(metrics),
                json.dumps(horizon_ablation),
                created_at,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_latest_phase3_benchmark(db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    """Fetch the most recent Phase 3 tabular benchmark record."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT *
            FROM phase3_benchmarks
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()
    if row is None:
        return None
    record = dict(row)
    record["metrics"] = json.loads(record.pop("metrics_json"))
    record["horizon_ablation"] = json.loads(record.pop("horizon_ablation_json"))
    return record


def log_phase4_results(
    *,
    target_col: str,
    n_splits: int,
    total_oof_samples: int,
    device: str,
    peak_vram_mb: float,
    wall_clock_seconds: float,
    best_model_by_auc: str,
    best_roc_auc: float,
    ablation_metrics: list[dict[str, Any]],
    chart_ablation: list[dict[str, Any]],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Insert a Phase 4 multimodal & ablation summary into option_edge.db."""
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO phase4_multimodal (
                target_col,
                n_splits,
                total_oof_samples,
                device,
                peak_vram_mb,
                wall_clock_seconds,
                best_model_by_auc,
                best_roc_auc,
                ablation_metrics_json,
                chart_ablation_json,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                target_col,
                int(n_splits),
                int(total_oof_samples),
                str(device),
                round(float(peak_vram_mb), 2),
                round(float(wall_clock_seconds), 3),
                str(best_model_by_auc),
                round(float(best_roc_auc), 6),
                json.dumps(ablation_metrics),
                json.dumps(chart_ablation),
                created_at,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_latest_phase4_results(db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    """Fetch the most recent Phase 4 multimodal benchmark record."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT *
            FROM phase4_multimodal
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()
    if row is None:
        return None
    record = dict(row)
    record["ablation_metrics"] = json.loads(record.pop("ablation_metrics_json"))
    record["chart_ablation"] = json.loads(record.pop("chart_ablation_json"))
    return record


def log_phase5_benchmark(
    *,
    checkpoint_path: str | Path,
    eval_samples: int,
    eval_date_start: str,
    eval_date_end: str,
    ort_provider: str,
    pt_cpu_b1_ms: float,
    onnx_int8_b1_ms: float,
    int8_speedup_vs_pt_cpu: float,
    int8_size_mb: float,
    int8_size_reduction_x: float,
    int8_max_prob_diff: float,
    benchmark_rows: list[dict[str, Any]],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Insert a Phase 5 ONNX inference benchmark summary into option_edge.db."""
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO phase5_inference_benchmarks (
                checkpoint_path,
                eval_samples,
                eval_date_start,
                eval_date_end,
                ort_provider,
                pt_cpu_b1_ms,
                onnx_int8_b1_ms,
                int8_speedup_vs_pt_cpu,
                int8_size_mb,
                int8_size_reduction_x,
                int8_max_prob_diff,
                benchmark_json,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(Path(checkpoint_path).resolve()),
                int(eval_samples),
                str(eval_date_start),
                str(eval_date_end),
                str(ort_provider),
                round(float(pt_cpu_b1_ms), 4),
                round(float(onnx_int8_b1_ms), 4),
                round(float(int8_speedup_vs_pt_cpu), 4),
                round(float(int8_size_mb), 4),
                round(float(int8_size_reduction_x), 4),
                round(float(int8_max_prob_diff), 8),
                json.dumps(benchmark_rows),
                created_at,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_latest_phase5_benchmark(db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    """Fetch the most recent Phase 5 inference benchmark record."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT *
            FROM phase5_inference_benchmarks
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()
    if row is None:
        return None
    record = dict(row)
    record["benchmark_rows"] = json.loads(record.pop("benchmark_json"))
    return record


def log_backtest_run(
    *,
    run_tag: str,
    summary_rows: list[dict[str, Any]],
    trade_rows: list[dict[str, Any]],
    date_start: str,
    date_end: str,
    n_days: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> tuple[int, int]:
    """Replace existing records for `run_tag` and insert backtest_results + backtest_trades."""
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM backtest_results WHERE run_tag = ?", (run_tag,))
        conn.execute("DELETE FROM backtest_trades WHERE run_tag = ?", (run_tag,))

        conn.executemany(
            """
            INSERT INTO backtest_results (
                run_tag, strategy, buy_ce_thresh, buy_pe_thresh, cost_bps,
                date_start, date_end, n_days,
                total_return_pct, annualized_return_pct, sharpe_ratio, sortino_ratio,
                max_drawdown_pct, win_rate_pct, profit_factor,
                n_trades, n_ce, n_pe, exposure_pct, avg_trade_ret_bps, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    run_tag,
                    str(r["strategy"]),
                    float(r["buy_ce_thresh"]),
                    float(r["buy_pe_thresh"]),
                    float(r["cost_bps"]),
                    date_start,
                    date_end,
                    int(n_days),
                    float(r["total_return_pct"]),
                    float(r["annualized_return_pct"]),
                    float(r["sharpe_ratio"]),
                    float(r["sortino_ratio"]),
                    float(r["max_drawdown_pct"]),
                    float(r["win_rate_pct"]),
                    float(r["profit_factor"]),
                    int(r["n_trades"]),
                    int(r["n_ce"]),
                    int(r["n_pe"]),
                    float(r["exposure_pct"]),
                    float(r["avg_trade_ret_bps"]),
                    created_at,
                )
                for r in summary_rows
            ],
        )

        conn.executemany(
            """
            INSERT INTO backtest_trades (
                run_tag, strategy, trade_date, fold, regime_vol, regime_trend,
                prob_up, signal, position, fwd_ret_1d, gross_ret, cost_ret,
                net_ret, cum_equity, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    run_tag,
                    str(t["strategy"]),
                    str(t["trade_date"]),
                    int(t["fold"]),
                    str(t["regime_vol"]),
                    str(t["regime_trend"]),
                    float(t["prob_up"]),
                    str(t["signal"]),
                    int(t["position"]),
                    float(t["fwd_ret_1d"]),
                    float(t["gross_ret"]),
                    float(t["cost_ret"]),
                    float(t["net_ret"]),
                    float(t["cum_equity"]),
                    created_at,
                )
                for t in trade_rows
            ],
        )
        conn.commit()
    return len(summary_rows), len(trade_rows)


def get_backtest_trades(
    run_tag: str | None = None,
    limit: int = 200,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch recent backtest trades logged in option_edge.db (defaults to latest run_tag)."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        if run_tag is None:
            latest = conn.execute(
                "SELECT run_tag FROM backtest_trades ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if latest is None:
                return []
            run_tag = str(latest["run_tag"])
        rows = conn.execute(
            """
            SELECT trade_date, strategy, fold, regime_vol, regime_trend,
                   prob_up, signal, position, fwd_ret_1d, gross_ret, cost_ret,
                   net_ret, cum_equity
            FROM backtest_trades
            WHERE run_tag = ?
            ORDER BY trade_date DESC
            LIMIT ?
            """,
            (run_tag, int(limit)),
        ).fetchall()
    return [dict(r) for r in rows]


def log_real_option_trades(
    *,
    run_tag: str,
    trade_rows: list[dict[str, Any]],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Replace existing real NSE vertical-spread trades for `run_tag` and insert new rows."""
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cols = {
            r[1] for r in conn.execute("PRAGMA table_info(real_option_trades)").fetchall()
        }
        if "breakeven_price" not in cols:
            conn.execute("DROP TABLE IF EXISTS real_option_trades")
            conn.commit()
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM real_option_trades WHERE run_tag = ?", (run_tag,))
        conn.executemany(
            """
            INSERT INTO real_option_trades (
                run_tag, trade_id, entry_date, exit_date, expiry_date, dte_at_entry,
                spread_type, long_strike, short_strike, spot_at_entry, spot_at_exit,
                entry_debit, exit_value, max_profit_per_unit, breakeven_price,
                sleeve_weight, spread_return_pct, portfolio_impact_pct,
                holding_days, exit_reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    run_tag,
                    int(r["trade_id"]),
                    str(r["entry_date"]),
                    str(r["exit_date"]),
                    str(r["expiry_date"]),
                    int(r["dte_at_entry"]),
                    str(r["spread_type"]),
                    float(r["long_strike"]),
                    float(r["short_strike"]),
                    float(r["spot_at_entry"]),
                    float(r["spot_at_exit"]),
                    float(r["entry_debit"]),
                    float(r["exit_value"]),
                    float(r["max_profit_per_unit"]),
                    float(r["breakeven_price"]),
                    float(r["sleeve_weight"]),
                    float(r["spread_return_pct"]),
                    float(r["portfolio_impact_pct"]),
                    int(r["holding_days"]),
                    str(r["exit_reason"]),
                    created_at,
                )
                for r in trade_rows
            ],
        )
        conn.commit()
    return len(trade_rows)


def get_real_option_trades(
    run_tag: str | None = None,
    limit: int = 200,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch logged real NSE vertical-spread option trades from option_edge.db."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        if run_tag is None:
            latest = conn.execute(
                "SELECT run_tag FROM real_option_trades ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if latest is None:
                return []
            run_tag = str(latest["run_tag"])
        rows = conn.execute(
            """
            SELECT trade_id, entry_date, exit_date, expiry_date, dte_at_entry,
                   spread_type, long_strike, short_strike, spot_at_entry, spot_at_exit,
                   entry_debit, exit_value, max_profit_per_unit, breakeven_price,
                   sleeve_weight, spread_return_pct, portfolio_impact_pct,
                   holding_days, exit_reason
            FROM real_option_trades
            WHERE run_tag = ?
            ORDER BY entry_date DESC
            LIMIT ?
            """,
            (run_tag, int(limit)),
        ).fetchall()
    return [dict(r) for r in rows]


def log_phase7_stat_tests(
    *,
    test_rows: list[dict[str, Any]],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Replace and insert formal Phase 7 statistical significance test rows into option_edge.db."""
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM phase7_stat_tests")
        conn.executemany(
            """
            INSERT INTO phase7_stat_tests (
                test_name, comparison, metric, stat_value, diff_value,
                ci_95_low, ci_95_high, p_value, significance_badge, interpretation, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    str(r["test_name"]),
                    str(r["comparison"]),
                    str(r["metric"]),
                    float(r["stat_value"]),
                    float(r["diff_value"]),
                    float(r["ci_95_low"]),
                    float(r["ci_95_high"]),
                    float(r["p_value"]),
                    str(r["significance_badge"]),
                    str(r["interpretation"]),
                    created_at,
                )
                for r in test_rows
            ],
        )
        conn.commit()
    return len(test_rows)


def log_banknifty_validation(
    *,
    validation_report: dict[str, Any],
    dataset_rows: int,
    date_start: str,
    date_end: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Log Bank Nifty Step A1 Black-76 validation & dataset summary into SQLite."""
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    cov = validation_report["coverage"]
    fwd = validation_report["forward_parity_vs_future"]
    rep = validation_report["solver_repricing"]
    vix = validation_report["atm_iv_vs_india_vix"]
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO banknifty_validation_reports (
                symbol, sessions, total_contract_days, liquid_pct, iv_solved_pct,
                fwd_err_median_bp, reprice_max_err, vix_corr, dataset_rows,
                date_start, date_end, report_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(validation_report.get("symbol", "BANKNIFTY")),
                int(cov["sessions"]),
                int(cov["total_contract_days"]),
                float(cov["liquid_pct"]),
                float(cov["iv_solved_all_pct"]),
                float(fwd["abs_err_median_bp"]),
                float(rep["max_abs_error"]),
                float(vix["pearson_corr"]),
                int(dataset_rows),
                str(date_start),
                str(date_end),
                json.dumps(validation_report),
                created_at,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def log_banknifty_backtest(
    *,
    summary_rows: list[dict[str, Any]],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Replace and insert Bank Nifty backtest summary rows into isolated SQLite table."""
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM banknifty_backtest_results")
        conn.executemany(
            """
            INSERT INTO banknifty_backtest_results (
                mode, strategy, cost_bps, total_return_pct, annualized_return_pct,
                sharpe_ratio, sortino_ratio, max_drawdown_pct, calmar_ratio,
                win_rate_pct, profit_factor, n_trades, total_turnover, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    str(r["mode"]),
                    str(r["strategy"]),
                    float(r["cost_bps"]),
                    float(r["total_return_pct"]),
                    float(r["annualized_return_pct"]),
                    float(r["sharpe_ratio"]),
                    float(r["sortino_ratio"]),
                    float(r["max_drawdown_pct"]),
                    float(r["calmar_ratio"]),
                    float(r["win_rate_pct"]),
                    float(r["profit_factor"]),
                    int(r["n_trades"]),
                    float(r["total_turnover"]),
                    created_at,
                )
                for r in summary_rows
            ],
        )
        conn.commit()
    return len(summary_rows)


def log_banknifty_real_option_trades(
    *,
    run_tag: str,
    trade_rows: list[dict[str, Any]],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Replace and insert Bank Nifty real vertical-spread trades into isolated SQLite table."""
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM banknifty_real_option_trades WHERE run_tag = ?", (run_tag,))
        conn.executemany(
            """
            INSERT INTO banknifty_real_option_trades (
                run_tag, trade_id, entry_date, exit_date, expiry_date, dte_at_entry,
                spread_type, long_strike, short_strike, spot_at_entry, spot_at_exit,
                entry_debit, exit_value, max_profit_per_unit, breakeven_price,
                sleeve_weight, spread_return_pct, portfolio_impact_pct,
                holding_days, exit_reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    str(run_tag),
                    int(r["trade_id"]),
                    str(r["entry_date"]),
                    str(r["exit_date"]),
                    str(r["expiry_date"]),
                    int(r["dte_at_entry"]),
                    str(r["spread_type"]),
                    float(r["long_strike"]),
                    float(r["short_strike"]),
                    float(r["spot_at_entry"]),
                    float(r["spot_at_exit"]),
                    float(r["entry_debit"]),
                    float(r["exit_value"]),
                    float(r["max_profit_per_unit"]),
                    float(r["breakeven_price"]),
                    float(r["sleeve_weight"]),
                    float(r["spread_return_pct"]),
                    float(r["portfolio_impact_pct"]),
                    int(r["holding_days"]),
                    str(r["exit_reason"]),
                    created_at,
                )
                for r in trade_rows
            ],
        )
        conn.commit()
    return len(trade_rows)
