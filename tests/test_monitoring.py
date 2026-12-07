from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from monitoring.drift_and_performance import evaluate_weekly_batch
from monitoring.limitations import flag_known_limitations, split_real_vs_limitations
from monitoring.retraining_trigger import evaluate_retraining_trigger


def test_flag_known_limitations_separates_covid_and_stockout():
    df = pl.DataFrame(
        {
            "article_id": ["a1", "a2", "a3"],
            "week_start": [date(2020, 4, 1), date(2020, 7, 15), date(2020, 7, 15)],
            "units_sold": [10.0, 0.0, 15.0],
            "y_pred": [10.0, 8.0, 14.0],
        }
    )
    tagged = flag_known_limitations(df)
    clean_df, lim_df = split_real_vs_limitations(tagged)

    assert tagged["is_covid_window"].to_list() == [True, False, False]
    assert tagged["is_stockout_or_delisting"].to_list() == [False, True, False]
    assert clean_df.height == 1
    assert clean_df["article_id"].to_list() == ["a3"]
    assert lim_df.height == 2


def test_retraining_trigger_normal_and_triggered():
    normal_history = [
        {"drift_share": 0.10, "clean_rolling_wape": 0.34},
        {"drift_share": 0.35, "clean_rolling_wape": 0.36},
    ]
    res_normal = evaluate_retraining_trigger(normal_history, baseline_val_wape=0.35)
    assert res_normal["retrain"] is False

    drift_history = [
        {"drift_share": 0.40, "clean_rolling_wape": 0.35},
        {"drift_share": 0.50, "clean_rolling_wape": 0.36},
    ]
    res_drift = evaluate_retraining_trigger(drift_history, baseline_val_wape=0.35)
    assert res_drift["retrain"] is True
    assert any("consecutive" in r for r in res_drift["reasons"])

    wape_history = [
        {"drift_share": 0.10, "clean_rolling_wape": 0.42},
    ]
    res_wape = evaluate_retraining_trigger(wape_history, baseline_val_wape=0.35)
    assert res_wape["retrain"] is True
    assert any("WAPE" in r for r in res_wape["reasons"])


def test_evaluate_weekly_batch_with_evidently(tmp_path: Path):
    rng = np.random.default_rng(7)
    ref_df = pl.DataFrame(
        {
            "article_id": [f"r{i}" for i in range(60)],
            "week_start": [date(2020, 2, 10)] * 60,
            "age_week": rng.integers(4, 10, size=60),
            "units_sold": rng.poisson(10.0, size=60).astype(float),
            "y_pred": rng.poisson(10.0, size=60).astype(float),
        }
    )
    cur_df = pl.DataFrame(
        {
            "article_id": [f"c{i}" for i in range(60)],
            "week_start": [date(2020, 7, 13)] * 60,
            "age_week": rng.integers(4, 10, size=60),
            "units_sold": rng.poisson(10.0, size=60).astype(float),
            "y_pred": rng.poisson(10.0, size=60).astype(float),
        }
    )
    html_out = tmp_path / "drift.html"
    record = evaluate_weekly_batch(
        reference_df=ref_df,
        current_df=cur_df,
        feature_cols=["age_week"],
        week_label="2020-07-13",
        html_output_path=html_out,
    )
    assert record["week_label"] == "2020-07-13"
    assert record["clean_rolling_wape"] is not None
    assert 0.0 <= record["drift_share"] <= 1.0
    assert html_out.exists()
