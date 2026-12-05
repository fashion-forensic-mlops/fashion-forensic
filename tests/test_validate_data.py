import datetime as dt
from pathlib import Path

import polars as pl
import pytest

from src.validation.validate_data import (
    ValidationError,
    validate_forecasting_dataset,
    validate_splits,
    validate_weekly_panel,
)


def _write_panel(path: Path, rows: list[dict]) -> Path:
    df = pl.DataFrame(rows)
    df.write_parquet(path)
    return path


def test_validate_weekly_panel_valid(tmp_path: Path):
    p = _write_panel(
        tmp_path / "weekly_panel.parquet",
        [
            {
                "article_id": 101,
                "birth_date": dt.date(2020, 1, 1),
                "birth_week": dt.date(2020, 1, 6),
                "week_start": dt.date(2020, 1, 6),
                "age_week": 0,
                "units_sold": 12,
            },
            {
                "article_id": 101,
                "birth_date": dt.date(2020, 1, 1),
                "birth_week": dt.date(2020, 1, 6),
                "week_start": dt.date(2020, 1, 13),
                "age_week": 1,
                "units_sold": 0,
            },
        ],
    )
    validate_weekly_panel(p)


def test_validate_weekly_panel_rejects_pre_birth_and_negative_units(tmp_path: Path):
    pre_birth_path = _write_panel(
        tmp_path / "bad_panel.parquet",
        [
            {
                "article_id": 101,
                "birth_date": dt.date(2020, 1, 10),
                "birth_week": dt.date(2020, 1, 13),
                "week_start": dt.date(2020, 1, 6),
                "age_week": 0,
                "units_sold": 5,
            }
        ],
    )
    with pytest.raises(ValidationError, match="week_start < birth_week"):
        validate_weekly_panel(pre_birth_path)

    neg_units_path = _write_panel(
        tmp_path / "neg_units.parquet",
        [
            {
                "article_id": 101,
                "birth_date": dt.date(2020, 1, 1),
                "birth_week": dt.date(2020, 1, 6),
                "week_start": dt.date(2020, 1, 6),
                "age_week": 0,
                "units_sold": -1,
            }
        ],
    )
    with pytest.raises(ValidationError, match="Invalid units_sold"):
        validate_weekly_panel(neg_units_path)


def test_validate_splits_valid_and_detects_product_leakage(tmp_path: Path):
    good_path = tmp_path / "good_splits.parquet"
    pl.DataFrame(
        [
            {"article_id": 1, "product_code": 500, "split": "train"},
            {"article_id": 2, "product_code": 500, "split": "train"},
            {"article_id": 3, "product_code": 600, "split": "val"},
        ]
    ).write_parquet(good_path)
    validate_splits(good_path)

    bad_path = tmp_path / "bad_splits.parquet"
    pl.DataFrame(
        [
            {"article_id": 1, "product_code": 500, "split": "train"},
            {"article_id": 2, "product_code": 500, "split": "test"},
        ]
    ).write_parquet(bad_path)
    with pytest.raises(ValidationError, match="Split leakage"):
        validate_splits(bad_path)


def test_validate_forecasting_dataset_valid_and_rejects_ineligible_targets(tmp_path: Path):
    target_cols = {f"target_units_age_{age}": 1.0 for age in range(4, 10)}
    ineligible_targets = {f"target_units_age_{age}": None for age in range(4, 10)}

    good_path = tmp_path / "good_forecast.parquet"
    pl.DataFrame(
        [
            {"article_id": 1, "split": "train", "forecast_eligible": True, **target_cols},
            {"article_id": 2, "split": "val", "forecast_eligible": False, **ineligible_targets},
        ]
    ).write_parquet(good_path)
    validate_forecasting_dataset(good_path)

    leaked_targets = {**ineligible_targets, "target_units_age_6": 3.0}
    bad_path = tmp_path / "bad_forecast.parquet"
    pl.DataFrame(
        [{"article_id": 2, "split": "val", "forecast_eligible": False, **leaked_targets}]
    ).write_parquet(bad_path)
    with pytest.raises(ValidationError, match="Target leakage"):
        validate_forecasting_dataset(bad_path)
