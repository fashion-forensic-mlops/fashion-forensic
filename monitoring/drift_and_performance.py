from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl

from monitoring.limitations import flag_known_limitations, split_real_vs_limitations
from src.evaluation.metrics import concordance_index, evaluate_forecast


def _forecast_metrics_allow_zero_actual(y_true, y_pred) -> dict[str, float | None]:
    actual = [float(value) for value in y_true]
    predicted = [float(value) for value in y_pred]
    if not actual:
        return {
            "wape": None,
            "mae": None,
            "bias": None,
            "pred_zero_week_fraction": None,
            "actual_zero_week_fraction": None,
        }
    if sum(abs(value) for value in actual) > 0.0:
        return evaluate_forecast(actual, predicted)

    count = len(actual)
    return {
        "wape": None,
        "mae": sum(abs(y - yhat) for y, yhat in zip(actual, predicted)) / count,
        "bias": sum(yhat - y for y, yhat in zip(actual, predicted)) / count,
        "pred_zero_week_fraction": sum(value <= 0.0 for value in predicted) / count,
        "actual_zero_week_fraction": 1.0,
    }


def _run_evidently_drift(
    reference_pd: pd.DataFrame,
    current_pd: pd.DataFrame,
    html_output_path: Path | None = None,
) -> dict[str, Any]:
    """Run Evidently DataDriftPreset and return drift summary + optional HTML report."""
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset

        report = Report(metrics=[DataDriftPreset()])
        snapshot = report.run(reference_data=reference_pd, current_data=current_pd)
        if html_output_path is not None:
            html_output_path.parent.mkdir(parents=True, exist_ok=True)
            snapshot.save_html(str(html_output_path))
        result_dict = snapshot.dict()
    except ImportError:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference_pd, current_data=current_pd)
        if html_output_path is not None:
            html_output_path.parent.mkdir(parents=True, exist_ok=True)
            report.save_html(str(html_output_path))
        result_dict = report.as_dict()

    drift_share = 0.0
    dataset_drift = False
    drifted_columns: list[str] = []

    for metric in result_dict.get("metrics", []):
        value = metric.get("value") if "value" in metric else metric.get("result", {})
        if isinstance(value, dict):
            if "share" in value:
                drift_share = float(value.get("share", 0.0))
            elif "share_of_drifted_columns" in value:
                drift_share = float(value.get("share_of_drifted_columns", 0.0))
            if "dataset_drift" in value:
                dataset_drift = bool(value.get("dataset_drift", False))
            if "count" in value and "number_of_columns" in value and value["number_of_columns"]:
                drift_share = float(value["count"]) / float(value["number_of_columns"])
        metric_id = str(metric.get("metric_id", metric.get("metric", "")))
        if "ValueDrift" in metric_id and isinstance(value, (int, float)):
            # Evidently 0.7 ValueDrift returns p-value or distance
            col_name = metric.get("config", {}).get("column")
            if col_name:
                drifted_columns.append(str(col_name))

    return {
        "drift_share": drift_share,
        "dataset_drift": dataset_drift,
        "drifted_columns_checked": drifted_columns,
    }


def evaluate_weekly_batch(
    reference_df: pl.DataFrame,
    current_df: pl.DataFrame,
    feature_cols: list[str],
    week_label: str,
    actual_col: str = "units_sold",
    pred_col: str = "y_pred",
    week_col: str = "week_start",
    covid_window_start: str = "2020-03-15",
    covid_window_end: str = "2020-06-30",
    stockout_zero_ratio_threshold: float = 0.80,
    html_output_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate drift (Evidently) and raw vs clean performance (M3 metrics) for one batch."""
    tagged_df = flag_known_limitations(
        current_df,
        week_col=week_col,
        actual_col=actual_col,
        pred_col=pred_col,
        covid_window_start=covid_window_start,
        covid_window_end=covid_window_end,
        stockout_zero_ratio_threshold=stockout_zero_ratio_threshold,
    )
    clean_df, limitation_df = split_real_vs_limitations(tagged_df)

    raw_metrics = _forecast_metrics_allow_zero_actual(
        tagged_df[actual_col].to_numpy(),
        tagged_df[pred_col].to_numpy(),
    )

    if clean_df.height > 0:
        clean_metrics = _forecast_metrics_allow_zero_actual(
            clean_df[actual_col].to_numpy(),
            clean_df[pred_col].to_numpy(),
        )
    else:
        clean_metrics = {
            "wape": None,
            "mae": None,
            "bias": None,
            "pred_zero_week_fraction": None,
            "actual_zero_week_fraction": None,
        }

    c_index_val: float | None = None
    if {"duration", "predicted_lifespan", "event"}.issubset(set(clean_df.columns)) and clean_df.height > 1:
        try:
            c_index_val = concordance_index(
                clean_df["duration"].to_numpy(),
                clean_df["predicted_lifespan"].to_numpy(),
                clean_df["event"].to_numpy(),
            )
        except ValueError:
            c_index_val = None

    drift_cols = [c for c in [*feature_cols, pred_col] if c in reference_df.columns and c in current_df.columns]
    ref_pd = reference_df.select(drift_cols).to_pandas()
    cur_pd = current_df.select(drift_cols).to_pandas()
    drift_summary = _run_evidently_drift(ref_pd, cur_pd, html_output_path=html_output_path)

    return {
        "week_label": week_label,
        "total_rows": tagged_df.height,
        "clean_rows": clean_df.height,
        "limitation_rows": limitation_df.height,
        "covid_rows": int(tagged_df["is_covid_window"].sum()),
        "stockout_rows": int(tagged_df["is_stockout_or_delisting"].sum()),
        "seasonality_rows": int(tagged_df["is_seasonality_shift"].sum()),
        "raw_rolling_wape": raw_metrics["wape"],
        "raw_mae": raw_metrics["mae"],
        "raw_bias": raw_metrics["bias"],
        "clean_rolling_wape": clean_metrics["wape"],
        "clean_mae": clean_metrics["mae"],
        "clean_bias": clean_metrics["bias"],
        "clean_c_index": c_index_val,
        "drift_share": drift_summary["drift_share"],
        "dataset_drift": drift_summary["dataset_drift"],
    }


def evaluate_six_week_article_horizons(
    aligned_df: pl.DataFrame,
    horizon_weeks: int = 6,
) -> dict[str, Any]:
    """Calculate H6 WAPE by summing each complete six-week article horizon first."""
    if horizon_weeks <= 0:
        raise ValueError("horizon_weeks must be positive.")
    required = {"article_id", "week_start", "units_sold", "y_pred"}
    missing = required - set(aligned_df.columns)
    if missing:
        raise ValueError(f"Aligned replay is missing columns: {', '.join(sorted(missing))}.")

    matched = aligned_df.filter(
        pl.col("y_pred").is_not_null() & pl.col("units_sold").is_not_null()
    )
    if matched.is_empty():
        return {
            "horizon_weeks": horizon_weeks,
            "horizon_candidate_articles": 0,
            "horizon_complete_articles": 0,
            "horizon_incomplete_articles": 0,
            "horizon_total_wape": None,
            "horizon_total_mae": None,
        }

    aggregations = [
        pl.col("week_start").sort().alias("_weeks"),
        pl.col("units_sold").sum().alias("_actual_total"),
        pl.col("y_pred").sum().alias("_predicted_total"),
    ]
    has_age_week = "age_week" in matched.columns
    if has_age_week:
        aggregations.append(pl.col("age_week").sort_by("week_start").alias("_ages"))
    grouped = matched.group_by("article_id").agg(aggregations)
    candidate_articles = grouped.height
    actual_totals: list[float] = []
    predicted_totals: list[float] = []

    for row in grouped.iter_rows(named=True):
        weeks = row["_weeks"]
        if len(weeks) != horizon_weeks:
            continue
        if any((weeks[index] - weeks[index - 1]).days != 7 for index in range(1, len(weeks))):
            continue
        if has_age_week and row["_ages"] != list(range(horizon_weeks)):
            continue
        actual_totals.append(float(row["_actual_total"]))
        predicted_totals.append(float(row["_predicted_total"]))

    complete_articles = len(actual_totals)
    wape: float | None = None
    horizon_mae: float | None = None
    if complete_articles and sum(abs(value) for value in actual_totals) > 0.0:
        horizon_metrics = evaluate_forecast(actual_totals, predicted_totals)
        wape = horizon_metrics["wape"]
        horizon_mae = horizon_metrics["mae"]

    return {
        "horizon_weeks": horizon_weeks,
        "horizon_candidate_articles": candidate_articles,
        "horizon_complete_articles": complete_articles,
        "horizon_incomplete_articles": candidate_articles - complete_articles,
        "horizon_total_wape": wape,
        "horizon_total_mae": horizon_mae,
    }


def append_history_jsonl(record: dict[str, Any], history_path: Path) -> None:
    """Keep the latest monitoring record for each weekly replay batch."""
    history_path.parent.mkdir(parents=True, exist_ok=True)
    records = load_history_jsonl(history_path)
    positions: dict[str, int] = {}
    deduplicated: list[dict[str, Any]] = []
    for previous in records:
        week_label = previous.get("week_label")
        if week_label is None:
            deduplicated.append(previous)
            continue
        key = str(week_label)
        if key in positions:
            deduplicated[positions[key]] = previous
        else:
            positions[key] = len(deduplicated)
            deduplicated.append(previous)

    week_label = record.get("week_label")
    if week_label is None:
        deduplicated.append(record)
    else:
        key = str(week_label)
        if key in positions:
            deduplicated[positions[key]] = record
        else:
            positions[key] = len(deduplicated)
            deduplicated.append(record)

    temporary_path = history_path.with_name(f"{history_path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as f:
        for item in deduplicated:
            f.write(json.dumps(item) + "\n")
    temporary_path.replace(history_path)


def load_history_jsonl(history_path: Path) -> list[dict[str, Any]]:
    """Load monitoring run records from JSONL history."""
    if not history_path.exists():
        return []
    records: list[dict[str, Any]] = []
    with history_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
