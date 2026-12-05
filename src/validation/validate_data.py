from pathlib import Path

import polars as pl


class ValidationError(AssertionError):
    """Raised when a dataset violates M3 contract or leakage rules."""


def validate_weekly_panel(path: Path) -> None:
    lf = pl.scan_parquet(path)
    schema = lf.collect_schema()

    required_cols = {"article_id", "birth_date", "birth_week", "week_start", "age_week", "units_sold"}
    missing = required_cols - set(schema.names())
    if missing:
        raise ValidationError(f"weekly_panel missing columns: {sorted(missing)}")

    stats = lf.select([
        pl.len().alias("rows"),
        pl.col("units_sold").null_count().alias("null_units"),
        pl.col("units_sold").min().alias("min_units"),
        pl.col("age_week").min().alias("min_age"),
        (pl.col("week_start") < pl.col("birth_week")).sum().alias("pre_birth_rows"),
    ]).collect().row(0, named=True)

    if stats["rows"] == 0:
        raise ValidationError("weekly_panel is empty")
    if stats["null_units"] > 0 or (stats["min_units"] is not None and stats["min_units"] < 0):
        raise ValidationError(f"Invalid units_sold: nulls={stats['null_units']}, min={stats['min_units']}")
    if stats["min_age"] is not None and stats["min_age"] < 0:
        raise ValidationError(f"Negative age_week found: {stats['min_age']}")
    if stats["pre_birth_rows"] > 0:
        raise ValidationError(f"Leakage/ordering error: {stats['pre_birth_rows']} rows have week_start < birth_week")


def validate_splits(path: Path) -> None:
    df = pl.read_parquet(path)
    required_cols = {"article_id", "product_code", "split"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValidationError(f"article_splits missing columns: {sorted(missing)}")

    if df["article_id"].null_count() > 0 or df["split"].null_count() > 0:
        raise ValidationError("Null article_id or split in article_splits")

    leaked_groups = (
        df.group_by("product_code")
        .agg(pl.col("split").n_unique().alias("n_splits"))
        .filter(pl.col("n_splits") > 1)
    )
    if leaked_groups.height > 0:
        raise ValidationError(f"Split leakage detected across {leaked_groups.height} product_code groups")


def validate_forecasting_dataset(path: Path) -> None:
    lf = pl.scan_parquet(path)
    target_cols = [f"target_units_age_{age}" for age in range(4, 10)]
    required_cols = {"article_id", "split", "forecast_eligible", *target_cols}
    missing = required_cols - set(lf.collect_schema().names())
    if missing:
        raise ValidationError(f"forecasting_dataset missing columns: {sorted(missing)}")

    ineligible_with_targets = (
        lf.filter(~pl.col("forecast_eligible"))
        .select([pl.col(c).is_not_null().sum().alias(c) for c in target_cols])
        .collect()
        .row(0, named=True)
    )
    leaked_rows = sum(ineligible_with_targets.values())
    if leaked_rows > 0:
        raise ValidationError(f"Target leakage on ineligible rows: {ineligible_with_targets}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    validate_weekly_panel(root / "data/processed/weekly_panel.parquet")
    validate_splits(root / "data/processed/article_splits.parquet")
    validate_forecasting_dataset(root / "data/processed/forecasting_dataset.parquet")
    print("M3 data validation checks passed.")
