"""Validation and prediction for the cold-start unit-sales task."""

from __future__ import annotations

import json
from collections.abc import Sequence
from numbers import Integral
from time import perf_counter

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, record_evaluation
from sklearn.dummy import DummyRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HORIZONS = (2, 4, 6)
HORIZON_ROUNDS = 60
HISTORY_COLUMNS = ["week", "round", "train_mae", "validation_mae"]


def validate_horizons(candidates):
    """Preserve the configured order and reject ambiguous or duplicate horizons."""
    if isinstance(candidates, np.ndarray):
        candidates = candidates.tolist()
    if not isinstance(candidates, Sequence) or not candidates:
        raise ValueError("Specify a nonempty sequence of forecast horizons.")
    if any(isinstance(n, bool) or not isinstance(n, Integral) or n <= 0 for n in candidates):
        raise ValueError("Each forecast horizon must be a positive integer.")
    horizons = tuple(map(int, candidates))
    if tuple(sorted(set(horizons))) != horizons:
        raise ValueError("Forecast horizons must be unique and strictly increasing.")
    return horizons


def _targets(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not values.size:
        raise ValueError("Expected a nonempty article-by-week sales target matrix.")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Sales targets must be finite and nonnegative.")
    return values


def _forecast_matrix(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Expected a finite article-by-week forecast matrix.")
    return np.maximum(values, 0)


def predict_sales(model, features):
    """Apply the same finite-value check and clipping in evaluation and inference."""
    return _forecast_matrix(model.predict(features))


def sales_metrics(targets, predictions):
    """Compute product-total and weekly errors, with WAPE in percentage units."""
    targets = _targets(targets)
    predictions = _forecast_matrix(predictions)
    if targets.shape != predictions.shape:
        raise ValueError("Sales targets and forecasts must have the same shape.")
    week_volume = targets.sum(axis=0)
    total_volume = week_volume.sum()
    weekly_errors = predictions - targets
    weekly_abs_errors = np.abs(weekly_errors)
    # Sum products' weekly signed errors before taking their absolute value.
    total_errors = predictions.sum(axis=1) - targets.sum(axis=1)
    metrics = {
        "wape_total_pct": float(100 * np.abs(total_errors).sum() / total_volume) if total_volume else np.nan,
        "wape_weekly_pct": float(100 * weekly_abs_errors.sum() / total_volume) if total_volume else np.nan,
        "wape_status": "ok" if total_volume else "unavailable_zero_volume",
        "mae_total": float(np.abs(total_errors).mean()),
        "bias_total": float(total_errors.mean()),
        "mae_weekly": float(weekly_abs_errors.mean()),
    }
    week_wape = np.divide(
        100 * weekly_abs_errors.sum(axis=0),
        week_volume,
        out=np.full(targets.shape[1], np.nan),
        where=week_volume > 0,
    )
    for week, (wape, mae) in enumerate(zip(week_wape, weekly_abs_errors.mean(axis=0)), 1):
        metrics[f"wape_week_{week}_pct"] = float(wape)
        metrics[f"mae_week_{week}"] = float(mae)
    return metrics


def _lightgbm_params(trees, seed, n_jobs):
    return {
        "n_estimators": trees,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "random_state": seed,
        "n_jobs": n_jobs,
        "verbosity": -1,
    }


def _lightgbm(trees, seed, n_jobs):
    return MultiOutputRegressor(LGBMRegressor(**_lightgbm_params(trees, seed, n_jobs)))


def _horizon_rule(wape, baseline, tolerance):
    """Return the minimum set and the longest qualifying column, if any."""
    available = np.isfinite(wape) & np.isfinite(baseline)
    minimum = np.min(wape, where=available, initial=np.inf)
    minima = available & np.isclose(wape, minimum, rtol=0, atol=1e-12)
    qualifying = np.flatnonzero(available & (wape < baseline) & (wape - minimum <= tolerance))
    selected = int(qualifying[-1]) if qualifying.size else None
    return minima, selected


def _bootstrap_wape(
    targets, predictions, product_codes, sample_count, seed, candidates=HORIZONS,
    *, baseline_predictions=None, tolerance=2,
):
    """Resample product codes jointly for every model and baseline horizon."""
    candidates = validate_horizons(candidates)
    targets, predictions = _targets(targets), _forecast_matrix(predictions)
    if targets.shape != predictions.shape or targets.shape[1] != candidates[-1]:
        raise ValueError("Bootstrap matrices must cover exactly the longest candidate horizon.")
    codes = pd.Series(product_codes, dtype="string")
    if len(codes) != len(targets) or codes.isna().any():
        raise ValueError("Each validation article needs a product_code for bootstrap.")
    group_index, groups = pd.factorize(codes, sort=True)
    columns = np.asarray(candidates) - 1
    actual = np.cumsum(targets, axis=1)[:, columns]
    forecast = np.cumsum(predictions, axis=1)[:, columns]
    quantities = [actual, np.abs(forecast - actual)]
    if baseline_predictions is not None:
        baseline = _forecast_matrix(baseline_predictions)
        if baseline.shape != targets.shape:
            raise ValueError("Baseline and model forecasts must have the same dimensions.")
        quantities.append(np.abs(np.cumsum(baseline, axis=1)[:, columns] - actual))
    grouped = np.zeros((len(groups), len(candidates), len(quantities)))
    np.add.at(grouped, group_index, np.stack(quantities, axis=-1))

    rng = np.random.default_rng(seed)
    samples = np.full((sample_count, len(candidates), len(quantities) - 1), np.nan)
    for iteration in range(sample_count):
        draw = rng.integers(len(groups), size=len(groups))
        totals = grouped[draw].sum(axis=0)
        volume = totals[:, :1]
        np.divide(100 * totals[:, 1:], volume, out=samples[iteration], where=volume > 0)

    model_samples = samples[:, :, 0]
    valid = np.isfinite(model_samples)
    intervals = np.full((2, len(candidates)), np.nan)
    for index in np.flatnonzero(valid.any(axis=0)):
        intervals[:, index] = np.percentile(model_samples[valid[:, index], index], [2.5, 97.5])
    if baseline_predictions is None:
        return intervals, valid.sum(axis=0)

    # Intervals use available draws per column. Rankings require complete paired draws.
    available = actual.sum(axis=0) > 0
    paired = valid[:, available].all(axis=1) & available.any()
    paired_count = int(paired.sum())
    counts = {name: np.zeros(len(candidates), dtype=int) for name in ("min", "tie", "selection", "fallback")}
    ties = 0
    for sample in samples[paired]:
        minima, selected = _horizon_rule(sample[:, 0], sample[:, 1], tolerance)
        counts["min"] += minima
        if minima.sum() > 1:
            counts["tie"] += minima
            ties += 1
        if selected is None:
            counts["fallback"][np.flatnonzero(minima)[0]] += 1
        else:
            counts["selection"][selected] += 1
    stats = {
        "wape_ci_low_pct": intervals[0],
        "wape_ci_high_pct": intervals[1],
        "bootstrap_valid_draws": valid.sum(axis=0),
        "bootstrap_paired_valid_draws": paired_count,
    }
    for name, count in counts.items():
        stats[f"bootstrap_{name}_count"] = count
        stats[f"bootstrap_{name}_frequency_pct"] = 100 * count / paired_count if paired_count else np.nan
    summary = {
        "requested_draws": int(sample_count),
        "valid_draws": paired_count,
        "tied_minimum_draws": ties,
        "draws_without_qualifier": int(counts["fallback"].sum()),
        "group_count": len(groups),
        "tie_rule": "Credit all minima within 1e-12 pp. Use the shortest tied minimum for exploratory fallback.",
    }
    return stats, summary


def _fit_horizon_weeks(X_train, y_train, X_val, y_val, seed, n_jobs):
    params = _lightgbm_params(HORIZON_ROUNDS, seed, n_jobs)
    predictions = np.empty_like(y_val)
    history, fits = [], []
    for column in range(y_train.shape[1]):
        week = column + 1
        train_target, val_target = y_train[:, column], y_val[:, column]
        model = LGBMRegressor(**params)
        evaluation = {}
        print(
            f"TRAINING week={week}/{y_train.shape[1]} seed={seed} n_train={len(y_train)} "
            f"n_validation={len(y_val)} eval_metric=l1 params={json.dumps(params, sort_keys=True)}",
            flush=True,
        )
        started = perf_counter()
        model.fit(
            X_train, train_target,
            eval_set=[(X_train, train_target), (X_val, val_target)],
            eval_names=["train", "validation"],
            eval_metric="l1",
            callbacks=[record_evaluation(evaluation)],
        )
        fit_seconds = perf_counter() - started
        started = perf_counter()
        predictions[:, column] = model.predict(X_val)
        predict_seconds = perf_counter() - started
        if not np.isfinite(predictions[:, column]).all():
            raise ValueError(f"Nonfinite raw forecast in week {week}.")
        history.append(pd.DataFrame({
            "week": week, "round": np.arange(1, HORIZON_ROUNDS + 1),
            "train_mae": evaluation["train"]["l1"],
            "validation_mae": evaluation["validation"]["l1"],
        }))
        fits.append({
            "week": week, "n_train": len(y_train), "n_validation": len(y_val),
            "fit_seconds": fit_seconds, "predict_seconds": predict_seconds, "params": params.copy(),
        })
        print(
            f"FITTED week={week}/{y_train.shape[1]} fit_seconds={fit_seconds:.3f} "
            f"predict_seconds={predict_seconds:.3f}",
            flush=True,
        )
    return predictions, pd.concat(history, ignore_index=True), fits


def _checked_history(history, width):
    if history is None:
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    history = pd.DataFrame(history).loc[:, HISTORY_COLUMNS].copy()
    expected = pd.MultiIndex.from_product([range(1, width + 1), range(1, HORIZON_ROUNDS + 1)])
    actual = pd.MultiIndex.from_frame(history[["week", "round"]])
    errors = history[["train_mae", "validation_mae"]].to_numpy(dtype=float)
    if not actual.sort_values().equals(expected) or not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("MAE history must cover each week and boosting round exactly once.")
    return history.sort_values(["week", "round"], ignore_index=True)


def run_horizon(
    X_train,
    y_train,
    X_val,
    y_val,
    val_product_codes,
    *,
    seed=42,
    bootstrap_samples=500,
    tolerance=2,
    required_horizon=None,
    n_jobs=2,
    candidates=HORIZONS,
    predictions=None,
    weekly_history=None,
):
    """Choose a validation horizon from one fit per week or verified cached predictions."""
    started = perf_counter()
    candidates = validate_horizons(candidates)
    y_train, y_val = _targets(y_train), _targets(y_val)
    width = candidates[-1]
    if y_train.shape[1] != width or y_val.shape[1] != width:
        raise ValueError(f"The horizon analysis requires complete {width}-week targets in both splits.")
    if len(X_train) != len(y_train) or len(X_val) != len(y_val):
        raise ValueError("Features and targets must contain the same article rows.")
    if len(val_product_codes) != len(y_val) or pd.isna(val_product_codes).any():
        raise ValueError("Each validation article needs a product_code for bootstrap.")
    if not isinstance(bootstrap_samples, Integral) or bootstrap_samples < 1 or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Bootstrap draws must be positive and horizon tolerance nonnegative.")
    if required_horizon is not None and required_horizon not in candidates:
        raise ValueError(f"The required horizon must be one of {candidates}.")

    if predictions is None:
        if weekly_history is not None:
            raise ValueError("Cached history requires its matching predictions.")
        predictions, weekly_history, fits = _fit_horizon_weeks(X_train, y_train, X_val, y_val, seed, n_jobs)
        fit_status = "FITTED"
    else:
        predictions = np.asarray(predictions, dtype=np.float64)
        if predictions.shape != y_val.shape:
            raise ValueError("Cached predictions must match validation article and week dimensions.")
        fits = []
        fit_status = "CACHED"
    prediction = _forecast_matrix(predictions)
    history = _checked_history(weekly_history, width)
    global_mean = np.broadcast_to(y_train.mean(axis=0), y_val.shape)
    comparison = pd.DataFrame(
        {
            "horizon": horizon,
            **sales_metrics(y_val[:, :horizon], prediction[:, :horizon]),
            "baseline_wape_total_pct": sales_metrics(
                y_val[:, :horizon], global_mean[:, :horizon]
            )["wape_total_pct"],
        }
        for horizon in candidates
    )
    stats, bootstrap_summary = _bootstrap_wape(
        y_val, prediction, val_product_codes, bootstrap_samples, seed, candidates,
        baseline_predictions=global_mean, tolerance=tolerance,
    )
    comparison = comparison.assign(**stats)
    comparison["gain_pp"] = comparison.baseline_wape_total_pct - comparison.wape_total_pct
    comparison["beats_baseline"] = comparison.gain_pp > 0
    comparison["gap_to_best_pp"] = comparison.wape_total_pct - comparison.wape_total_pct.min()
    minima, selected = _horizon_rule(
        comparison.wape_total_pct.to_numpy(), comparison.baseline_wape_total_pct.to_numpy(), tolerance
    )
    comparison["is_minimum"] = minima
    if not minima.any():
        horizon, decision = None, "unavailable_zero_volume"
    elif required_horizon is not None:
        horizon, decision = int(required_horizon), "required_horizon"
    elif selected is not None:
        horizon, decision = candidates[selected], "longest_qualifying_horizon"
    else:
        horizon = candidates[np.flatnonzero(minima)[0]]
        decision = "no_horizon_met_baseline_and_tolerance"

    comparison["selected"] = comparison.horizon.eq(horizon)
    comparison["decision"] = comparison["selected"].map({True: decision, False: ""})
    comparison.attrs.update({
        "runtime_seconds": perf_counter() - started,
        "fit_status": fit_status,
        "weekly_fits": fits,
        "weekly_history": history,
        "predictions": predictions,
        "bootstrap_summary": bootstrap_summary,
        "decision": decision,
    })
    return horizon, comparison


class CategoryMean:
    """Train-only per-category weekly mean with a global fallback."""

    def fit(self, categories, targets):
        categories = pd.Series(categories, dtype="string").reset_index(drop=True)
        targets = _targets(targets)
        if len(categories) != len(targets):
            raise ValueError("Category labels and sales targets must have equal lengths.")
        self.global_mean = targets.mean(axis=0)
        self.category_means = pd.DataFrame(targets).groupby(categories).mean()
        return self

    def predict(self, categories):
        categories = pd.Series(categories, dtype="string")
        means = self.category_means.reindex(categories).to_numpy()
        return np.where(np.isnan(means), self.global_mean, means)


def _candidates(seed, n_jobs):
    yield "mean", 1, {"strategy": "mean"}, DummyRegressor(strategy="mean")
    for version, trees in enumerate((100, 200), 1):
        params = {"n_estimators": trees, "learning_rate": 0.05, "num_leaves": 31}
        yield "lgbm", version, params, _lightgbm(trees, seed, n_jobs)
    for version, neighbors in enumerate((20, 50), 1):
        params = {"n_neighbors": neighbors, "weights": "distance", "metric": "euclidean"}
        model = make_pipeline(StandardScaler(), KNeighborsRegressor(**params, n_jobs=n_jobs))
        yield "knn", version, params, model
    for version, layers in enumerate(((64,), (128, 64)), 1):
        params = {"hidden_layer_sizes": layers, "early_stopping": True, "max_iter": 200}
        model = make_pipeline(StandardScaler(), MLPRegressor(**params, random_state=seed))
        yield "mlp", version, params, model


def _ranking(row):
    return row["wape_total_pct"], row["mae_total"], abs(row["bias_total"])


def fit_sales(
    X_train,
    y_train,
    X_val,
    y_val,
    *,
    train_categories=None,
    val_categories=None,
    seed=42,
    n_jobs=2,
):
    """Select deployable sales models by validation WAPE, MAE, then absolute bias."""
    y_train, y_val = _targets(y_train), _targets(y_val)
    if y_train.shape[1] != y_val.shape[1]:
        raise ValueError("Training and validation targets must use the same selected horizon.")
    if len(y_train) < 50:
        raise ValueError("At least 50 training articles are needed for the specified KNN comparison.")
    if (train_categories is None) != (val_categories is None):
        raise ValueError("Provide category metadata for both training and validation.")

    candidates = [
        (name, version, params, model, X_train, X_val)
        for name, version, params, model in _candidates(seed, n_jobs)
    ]
    if train_categories is not None:
        candidates.append(
            ("category-mean", 1, {}, CategoryMean(), train_categories, val_categories)
        )

    rows = []
    best_rows, models = {}, {}
    with threadpool_limits(limits=n_jobs):
        for name, version, params, model, train_features, val_features in candidates:
            started = perf_counter()
            model.fit(train_features, y_train)
            metrics = sales_metrics(y_val, predict_sales(model, val_features))
            row = {
                "model": name,
                "version": version,
                "horizon": y_train.shape[1],
                "params": json.dumps(params, sort_keys=True),
                "runtime_seconds": perf_counter() - started,
                **metrics,
            }
            if name == "mlp":
                iterations = model.named_steps["mlpregressor"].n_iter_
                row["iterations"] = iterations
                row["hit_iteration_limit"] = iterations >= params["max_iter"]
            print(
                f"Sales {name} v{version:02d} complete ({row['runtime_seconds']:.1f}s)",
                flush=True,
            )
            rows.append(row)
            if name not in best_rows or _ranking(row) < _ranking(best_rows[name]):
                best_rows[name], models[name] = row, model

    winner = min(
        (name for name in best_rows if name != "category-mean"),
        key=lambda name: _ranking(best_rows[name]),
    )
    for row in rows:
        row["best_in_family"] = row is best_rows[row["model"]]
        row["selected"] = row is best_rows[winner]
        row["better_than_global_mean"] = _ranking(row) < _ranking(best_rows["mean"])
    return winner, models, pd.DataFrame(rows)
