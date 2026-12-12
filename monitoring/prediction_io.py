from __future__ import annotations

import csv
from datetime import date, datetime
from math import isfinite
from pathlib import Path
from typing import Any

import polars as pl


KEY_COLUMNS = ["article_id", "week_start"]
PREDICTION_COLUMNS = [*KEY_COLUMNS, "y_pred"]


def _parse_week_start(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value

    text = str(value).strip()
    if not text:
        raise ValueError("week_start contains an empty value.")
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        pass

    for date_format in ("%m/%d/%Y", "%m/%d/%y", "%Y/%m/%d"):
        try:
            return datetime.strptime(text, date_format).date()
        except ValueError:
            continue
    raise ValueError(
        f"Unsupported week_start value {text!r}; use YYYY-MM-DD or M/D/YYYY."
    )


def _normalize_article_id(value: Any) -> str:
    if value is None:
        raise ValueError("article_id contains a missing value.")
    article_id = str(value).strip()
    if not article_id:
        raise ValueError("article_id contains an empty value.")
    # The M4 example CSV was exported from a numeric column and lost its leading zero.
    # Fashion article IDs are ten digits; leave nonnumeric IDs (including synthetic IDs) alone.
    if article_id.isdigit() and len(article_id) < 10:
        return article_id.zfill(10)
    return article_id


def _normalize_keys(df: pl.DataFrame, *, source: str) -> pl.DataFrame:
    missing = [column for column in KEY_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"{source} is missing required column(s): {', '.join(missing)}.")

    article_ids = [_normalize_article_id(value) for value in df["article_id"].to_list()]
    week_starts = [_parse_week_start(value) for value in df["week_start"].to_list()]
    if any(week.weekday() != 0 for week in week_starts):
        raise ValueError(f"Every {source} week_start must be a Monday.")

    return df.with_columns(
        pl.Series("article_id", article_ids, dtype=pl.String),
        pl.Series("week_start", week_starts, dtype=pl.Date),
    )


def _validate_unique_keys(df: pl.DataFrame, *, source: str) -> None:
    duplicates = (
        df.group_by(KEY_COLUMNS)
        .len()
        .filter(pl.col("len") > 1)
    )
    if duplicates.height:
        example = duplicates.select(KEY_COLUMNS).head(3).to_dicts()
        raise ValueError(f"{source} has duplicate article_id/week_start keys: {example}.")


def load_prediction_export(path: Path) -> pl.DataFrame:
    """Load an M4 CSV or Parquet export with article_id, week_start, and y_pred."""
    if not path.exists():
        raise FileNotFoundError(f"Prediction export not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        predictions = pl.read_parquet(path)
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            headers = reader.fieldnames or []
            missing = [column for column in PREDICTION_COLUMNS if column not in headers]
            if missing:
                raise ValueError(
                    f"Prediction CSV is missing required column(s): {', '.join(missing)}."
                )
            rows = list(reader)
        if not rows:
            raise ValueError(f"Prediction CSV has no data rows: {path}")
        try:
            prediction_values = [float(row["y_pred"]) for row in rows]
        except (TypeError, ValueError) as exc:
            raise ValueError("Prediction CSV y_pred values must be numeric.") from exc
        predictions = pl.DataFrame(
            {
                "article_id": [row["article_id"] for row in rows],
                "week_start": [row["week_start"] for row in rows],
                "y_pred": prediction_values,
            }
        )
    else:
        raise ValueError("Prediction export must be a .csv or .parquet file.")

    missing = [column for column in PREDICTION_COLUMNS if column not in predictions.columns]
    if missing:
        raise ValueError(f"Prediction export is missing required column(s): {', '.join(missing)}.")
    predictions = _normalize_keys(
        predictions.select(PREDICTION_COLUMNS), source="prediction export"
    )
    predictions = predictions.with_columns(pl.col("y_pred").cast(pl.Float64, strict=True))
    if any(value is None or not isfinite(value) for value in predictions["y_pred"].to_list()):
        raise ValueError("Prediction export y_pred values must be finite numbers.")
    _validate_unique_keys(predictions, source="prediction export")
    return predictions


def join_predictions_to_actuals(
    actuals: pl.DataFrame, predictions: pl.DataFrame
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Left-join predictions onto actuals and expose unmatched rows explicitly."""
    if "units_sold" not in actuals.columns:
        raise ValueError("Actual weekly panel must contain units_sold.")
    missing_prediction_columns = [
        column for column in PREDICTION_COLUMNS if column not in predictions.columns
    ]
    if missing_prediction_columns:
        raise ValueError(
            "Prediction export is missing required column(s): "
            f"{', '.join(missing_prediction_columns)}."
        )

    normalized_actuals = _normalize_keys(actuals, source="actual weekly panel")
    _validate_unique_keys(normalized_actuals, source="actual weekly panel")
    normalized_actuals = normalized_actuals.with_columns(
        pl.col("units_sold").cast(pl.Float64, strict=True)
    )
    normalized_predictions = _normalize_keys(
        predictions.select(PREDICTION_COLUMNS), source="prediction export"
    ).with_columns(pl.col("y_pred").cast(pl.Float64, strict=True))
    if any(
        value is None or not isfinite(value)
        for value in normalized_predictions["y_pred"].to_list()
    ):
        raise ValueError("Prediction export y_pred values must be finite numbers.")
    _validate_unique_keys(normalized_predictions, source="prediction export")

    actual_keys = normalized_actuals.select(KEY_COLUMNS)
    matched_predictions = normalized_predictions.join(actual_keys, on=KEY_COLUMNS, how="inner")
    predictions_without_actual = normalized_predictions.join(actual_keys, on=KEY_COLUMNS, how="anti")
    joined = normalized_actuals.join(
        normalized_predictions, on=KEY_COLUMNS, how="left", validate="1:1"
    ).with_columns(pl.col("y_pred").is_not_null().alias("prediction_matched"))

    stats = {
        "exported_prediction_rows": predictions.height,
        "predictions_with_actual": matched_predictions.height,
        "predictions_without_actual": predictions_without_actual.height,
        "actual_rows_without_prediction": joined.filter(~pl.col("prediction_matched")).height,
    }
    return joined, stats
