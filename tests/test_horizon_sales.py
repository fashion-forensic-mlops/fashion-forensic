"""Small deterministic contracts for horizon analysis. No external data or model fits."""

import numpy as np
import pandas as pd
import pytest

from coldstart import sales


def _cached_run(train, actual, forecast, *, candidates, groups=None, **settings):
    train, actual = np.asarray(train), np.asarray(actual)
    if groups is None:
        groups = np.arange(len(actual))
    return sales.run_horizon(
        np.zeros((len(train), 1)), train, np.zeros((len(actual), 1)), actual, groups,
        candidates=candidates, predictions=forecast, bootstrap_samples=41, **settings,
    )


@pytest.mark.parametrize("invalid", [(), [0], [-1, 1], [1, 1], [2, 1], [1.2, 2], [True, 2], "12"])
def test_horizons_are_strictly_increasing_positive_integers(invalid):
    with pytest.raises(ValueError):
        sales.validate_horizons(invalid)


def test_shared_horizon_targets_and_pooled_weekly_wape():
    selected, rows = _cached_run(
        [[3, 3]], [[2, 0], [2, 0]], [[1, 1], [1, 1]], candidates=(1, 2),
    )
    assert selected == 2
    assert rows["wape_total_pct"].tolist() == [50, 0]
    assert rows["wape_weekly_pct"].tolist() == [50, 100]
    assert rows["gain_pp"].tolist() == [0, 200]
    assert rows["mae_weekly"].tolist() == [1, 1]
    assert np.isnan(rows.loc[1, "wape_week_2_pct"])
    assert rows.attrs["fit_status"] == "CACHED"
    assert rows.attrs["weekly_history"].empty


def test_paired_draws_match_direct_group_resampling():
    groups = np.array(["A", "A", "B", "C", "C"])
    actual = np.array([[1, 0, 2], [2, 0, 1], [5, 3, 2], [2, 3, 0], [1, 4, 2]])
    forecast = np.array([[1, 1, 1], [1, -3, 2], [2, 4, 3], [3, 0, 3], [2, 0, 4]])
    train = np.array([[2, 1, 2], [3, 3, 0]])
    _, rows = _cached_run(train, actual, forecast, candidates=(1, 2, 3), groups=groups)

    rng = np.random.default_rng(42)
    minima, selected = np.zeros(3), np.zeros(3)
    samples = []
    for _ in range(41):
        draw = rng.choice(np.unique(groups), size=3, replace=True)
        articles = np.concatenate([np.flatnonzero(groups == group) for group in draw])
        observed = actual[articles].cumsum(axis=1)
        predictions = forecast[articles].clip(min=0).cumsum(axis=1)
        baseline = train.mean(axis=0).cumsum()
        model_error = 100 * np.abs(predictions - observed).sum(axis=0) / observed.sum(axis=0)
        mean_error = 100 * np.abs(baseline - observed).sum(axis=0) / observed.sum(axis=0)
        samples.append(model_error)
        minima += np.isclose(model_error, model_error.min(), rtol=0, atol=1e-12)
        winners = np.flatnonzero((model_error < mean_error) & (model_error - model_error.min() <= 2))
        if len(winners):
            selected[winners[-1]] += 1

    np.testing.assert_allclose(rows["wape_ci_low_pct"], np.percentile(samples, 2.5, axis=0))
    np.testing.assert_allclose(rows["wape_ci_high_pct"], np.percentile(samples, 97.5, axis=0))
    np.testing.assert_array_equal(rows["bootstrap_min_count"], minima)
    np.testing.assert_array_equal(rows["bootstrap_selection_count"], selected)
    np.testing.assert_allclose(rows["bootstrap_selection_frequency_pct"], 100 * selected / 41)
    np.testing.assert_array_equal(rows.attrs["predictions"], forecast)


def test_tied_minima_and_exploratory_fallback_are_reported_separately():
    selected, rows = _cached_run([[4, 2]], [[4, 2]], [[4, 2]], candidates=(1, 2))
    assert selected == 1
    assert rows["bootstrap_min_count"].tolist() == [41, 41]
    assert rows["bootstrap_tie_count"].tolist() == [41, 41]
    assert rows["bootstrap_selection_count"].tolist() == [0, 0]
    assert rows["bootstrap_fallback_count"].tolist() == [41, 0]
    assert rows.attrs["bootstrap_summary"]["draws_without_qualifier"] == 41
    assert rows.attrs["bootstrap_summary"]["tied_minimum_draws"] == 41


def test_zero_denominator_is_unavailable_and_cannot_win():
    selected, rows = _cached_run([[3, 3]], [[0, 1]], [[0, 1]], candidates=(1, 2))
    assert selected == 2
    assert np.isnan(rows.loc[0, "wape_total_pct"])
    assert rows["bootstrap_valid_draws"].tolist() == [0, 41]
    assert rows.loc[0, "wape_status"] == "unavailable_zero_volume"
    selected, rows = _cached_run([[1]], [[0]], [[1]], candidates=(1,))
    assert selected is None and not rows["selected"].any()
    assert np.isnan(rows.loc[0, "bootstrap_selection_frequency_pct"])
    assert rows.attrs["bootstrap_summary"]["valid_draws"] == 0


def test_legacy_defaults_and_shape_checks():
    x, y = np.ones((2, 1)), np.ones((2, 6))
    selected, rows = sales.run_horizon(x, 2 * y, x, y, [1, 2], predictions=y, bootstrap_samples=4)
    assert selected == 6
    assert rows["horizon"].tolist() == [2, 4, 6]
    interval, draws = sales._bootstrap_wape(y, y, [1, 2], 4, 42)
    assert interval.shape == (2, 3) and draws.tolist() == [4, 4, 4]
    with pytest.raises(ValueError, match="complete 12-week"):
        sales.run_horizon(x, y, x, y, [1, 2], candidates=range(1, 13), predictions=y)
    with pytest.raises(ValueError, match="dimensions"):
        sales.run_horizon(x, y, x, y, [1, 2], predictions=y[:, :-1])
    with pytest.raises(ValueError, match="finite"):
        sales.run_horizon(x, y, x, y, [1, 2], predictions=np.full_like(y, -np.inf))


def test_weekly_fit_contract_with_spy_and_cached_replay(monkeypatch, capsys):
    calls = []

    class RegressorSpy:
        def __init__(self, **params):
            assert params["n_estimators"] == 60 and params["random_state"] == 42

        def fit(self, features, target, *, eval_set, eval_names, eval_metric, callbacks):
            assert eval_names == ["train", "validation"] and eval_metric == "l1"
            assert eval_set[0][0] is features and eval_set[0][1] is target
            assert len(eval_set[1][1]) == 2
            assert len(callbacks) == 1
            callbacks[0].update({"train": {"l1": [1] * 60}, "validation": {"l1": [2] * 60}})
            calls.append(target.copy())

        def predict(self, features):
            return np.ones(len(features))

    monkeypatch.setattr(sales, "LGBMRegressor", RegressorSpy)
    monkeypatch.setattr(sales, "record_evaluation", lambda records: records)
    args = (np.zeros((3, 1)), np.full((3, 12), 2), np.zeros((2, 1)), np.ones((2, 12)), ["A", "B"])
    selected, rows = sales.run_horizon(*args, candidates=range(1, 13), bootstrap_samples=3)
    assert selected == 12 and len(calls) == 12
    log = capsys.readouterr().out
    assert log.count("TRAINING week=") == log.count("FITTED week=") == 12
    history = rows.attrs["weekly_history"]
    assert history.shape == (720, 4) and len(rows.attrs["weekly_fits"]) == 12
    cached, replay = sales.run_horizon(
        *args, candidates=range(1, 13), bootstrap_samples=3,
        predictions=rows.attrs["predictions"], weekly_history=history,
    )
    assert cached == selected and len(calls) == 12
    pd.testing.assert_frame_equal(replay, rows)
    with pytest.raises(ValueError, match="each week"):
        sales.run_horizon(
            *args, candidates=range(1, 13), bootstrap_samples=3,
            predictions=rows.attrs["predictions"], weekly_history=history.iloc[:-1],
        )
