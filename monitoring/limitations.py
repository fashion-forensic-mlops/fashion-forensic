from __future__ import annotations

from datetime import date

import polars as pl


def flag_known_limitations(
    df: pl.DataFrame,
    week_col: str = "week_start",
    actual_col: str = "units_sold",
    pred_col: str = "y_pred",
    covid_window_start: str = "2020-03-15",
    covid_window_end: str = "2020-06-30",
    stockout_zero_ratio_threshold: float = 0.80,
    seasonality_months: list[int] | None = None,
) -> pl.DataFrame:
    """Tag rows affected by known limitations (COVID-19, stockout/delisting, seasonality).

    Returns the input DataFrame with boolean flag columns:
    - `is_covid_window`
    - `is_stockout_or_delisting`
    - `is_seasonality_shift`
    - `is_known_limitation` (True if COVID-19 or stockout/delisting)
    """
    if df.is_empty():
        return df.with_columns(
            pl.lit(False).alias("is_covid_window"),
            pl.lit(False).alias("is_stockout_or_delisting"),
            pl.lit(False).alias("is_seasonality_shift"),
            pl.lit(False).alias("is_known_limitation"),
        )

    start_dt = date.fromisoformat(covid_window_start)
    end_dt = date.fromisoformat(covid_window_end)
    season_months = seasonality_months if seasonality_months is not None else [11, 12, 1, 2]

    week_expr = pl.col(week_col).cast(pl.Date)
    covid_expr = (week_expr >= start_dt) & (week_expr <= end_dt)
    seasonality_expr = week_expr.dt.month().is_in(season_months)

    # Stockout / delisting: actual units_sold == 0 while model predicts > 0,
    # or article-level zero_ratio >= stockout_zero_ratio_threshold.
    if "article_id" in df.columns:
        tagged = df.with_columns(
            (pl.col(actual_col) == 0).cast(pl.Float64).mean().over("article_id").alias("_article_zero_ratio")
        )
        stockout_expr = (
            (pl.col(actual_col) == 0) & (pl.col(pred_col) > 0)
        ) | (pl.col("_article_zero_ratio") >= stockout_zero_ratio_threshold)
    else:
        tagged = df
        stockout_expr = (pl.col(actual_col) == 0) & (pl.col(pred_col) > 0)

    tagged = tagged.with_columns(
        covid_expr.alias("is_covid_window"),
        stockout_expr.alias("is_stockout_or_delisting"),
        seasonality_expr.alias("is_seasonality_shift"),
    )

    if "_article_zero_ratio" in tagged.columns:
        tagged = tagged.drop("_article_zero_ratio")

    return tagged.with_columns(
        (pl.col("is_covid_window") | pl.col("is_stockout_or_delisting")).alias("is_known_limitation")
    )


def split_real_vs_limitations(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Separate clean rows (for real drift/performance) from known-limitation rows."""
    if "is_known_limitation" not in df.columns:
        raise ValueError("DataFrame must be tagged with `flag_known_limitations` first.")
    clean_df = df.filter(~pl.col("is_known_limitation"))
    limitation_df = df.filter(pl.col("is_known_limitation"))
    return clean_df, limitation_df
