import numpy as np
import pandas as pd
import pytest

from coldstart.lifecycle import (
    build_lifecycle_targets,
    predict_survival,
    survival_medians,
)


def test_w4_uses_complete_pre_cutoff_weeks_and_preserves_censoring():
    articles = pd.DataFrame({
        "article_id": [10, 20, 30, 40, 50],
        "first_sale_date": pd.to_datetime(["2020-01-07", "2020-01-07", "2020-02-04", "2020-02-13", None]),
        "split": ["train"] * 5,
    })
    panel = pd.DataFrame({
        "article_id": [10, 10, 20, 20, 30],
        "week_start": pd.to_datetime(["2020-01-06", "2020-02-10", "2020-01-06", "2020-01-13", "2020-02-03"]),
        "units_sold": [1, 40, 1, 1, 1],
    })

    targets, audit = build_lifecycle_targets(panel, articles, {"train": "2020-02-12"}, split="train")

    assert list(targets.index) == ["0000000010", "0000000020"]
    assert targets["event"].tolist() == [True, False]
    assert targets["duration"].tolist() == [1, 5]
    assert targets["event_observed_w8"].tolist() == [False, False]
    assert pd.isna(targets["death_age_week_w4"].iloc[1])
    assert pd.isna(targets["censor_age_week_w4"].iloc[0])
    assert audit["last_complete_week"] == "2020-02-03"
    assert audit["excluded_under_one_week"] == 1
    assert audit["excluded_at_or_after_cutoff"] == 1
    assert audit["excluded_missing_first_sale"] == 1


def test_survival_medians_cross_at_or_below_half_and_preserve_grid_limit():
    weeks = np.array([1, 2, 3])
    x = np.ones((2, 1))
    fallback = np.array([0.9, 0.8, 0.7])
    bundle = {
        "weeks": weeks,
        "winner": "km-category",
        "models": {"km-category": {"global_curve": fallback, "category_curves": {"A": [0.9, 0.5, 0.3]}}},
    }

    curves = predict_survival(bundle, x, categories=["A", "unknown"])

    assert np.all(np.diff(curves, axis=1) <= 0)
    assert np.all((curves >= 0) & (curves <= 1))
    assert survival_medians(curves, weeks) == [2, None]
    np.testing.assert_array_equal(curves[1], fallback)


def test_terminal_partial_sale_updates_last_sale_without_extending_coverage():
    articles = pd.DataFrame({"article_id": [10], "first_sale_date": ["2020-01-07"], "split": ["test"]})
    panel = pd.DataFrame({"article_id": [10, 10], "week_start": ["2020-01-06", "2020-02-10"], "units_sold": [3, 1]})

    targets, audit = build_lifecycle_targets(
        panel, articles, {"test": "2020-02-12"}, split="test", include_observed_partial_week=True
    )

    assert targets["last_positive_sales_week"].iloc[0] == pd.Timestamp("2020-02-10")
    assert targets["event"].tolist() == [False]
    assert targets["complete_zero_weeks_after_last_sale"].tolist() == [0]
    assert targets["duration"].tolist() == [5]
    assert audit["last_complete_week"] == "2020-02-03"
    assert audit["includes_terminal_partial_sales"]


@pytest.mark.parametrize("curve", [[0.9, 0.4, 0.5], [0.9, np.nan, 0.5], [1.1, 0.9, 0.5]])
def test_invalid_survival_probabilities_are_rejected(curve):
    with pytest.raises(ValueError, match="Survival probabilities"):
        survival_medians([curve], [1, 2, 3])
