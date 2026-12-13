"""Read-only H=6 sales replay and retrospective validation charts."""

import json
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from threadpoolctl import threadpool_limits

from .data import load_horizon_inputs
from .experiment import read_json, sha256
from .sales import predict_sales, sales_metrics

ACTUAL = "#294862"
FORECAST = "#00796b"


def _show(fig, folder, name):
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / f"{name}.png", dpi=140, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(fig)


def _points(series, row, metric, values, steps=None):
    if steps is None:
        steps = range(1, len(values) + 1)
    for step, value in zip(steps, values, strict=True):
        series.append((row.model, int(row.version), metric, int(step), float(value)))


def _knn_chart(rows, n_val, series, figures):
    tried = rows.loc[rows.model == "knn"].copy()
    if tried.empty:
        print("MISSING  KNN validation results in sales_validation.csv")
        return
    tried["k"] = [json.loads(params)["n_neighbors"] for params in tried.params]
    tried = tried.sort_values("k")
    fig, ax = plt.subplots(figsize=(8.8, 3.5), layout="constrained")
    ax.scatter(tried.k, tried.wape_total_pct, color=FORECAST, s=70, zorder=3)
    for row in tried.itertuples():
        _points(series, row, "validation_wape_total_pct", [row.wape_total_pct], [row.k])
        ax.annotate(
            f"v{row.version:02d} · {row.wape_total_pct:.2f}%",
            (row.k, row.wape_total_pct), xytext=(0, 10), textcoords="offset points", ha="center",
        )
    ax.set(xticks=tried.k, xlabel="Number of neighbors (k)", ylabel="Total validation WAPE (%)")
    ax.set_title("Analogue KNN · H=6 validation error at tested k values", loc="left")
    ax.margins(x=0.22, y=0.45)
    ax.grid(axis="y", alpha=0.2)
    sources = " · ".join(tried.source_run_name)
    fig.supxlabel(f"Validation n={n_val:,} articles  |  {sources}", fontsize=9, color=ACTUAL)
    _show(fig, figures, "sales_knn")


def _mlp_chart(mlp, row, n_train, series, figures):
    traces = [
        ("loss_curve_", "training_loss", "Training objective", "Loss (half squared error + penalty)"),
        ("validation_scores_", "internal_validation_r2", "Internal validation", "Internal R²"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.7), layout="constrained")
    best_epoch = None
    for ax, (attribute, metric, title, unit) in zip(axes, traces, strict=True):
        values = getattr(mlp, attribute, None)
        if values is None or not len(values) or not np.isfinite(values).all():
            ax.set_axis_off()
            ax.text(0.5, 0.5, f"MISSING  {attribute} unavailable", ha="center", transform=ax.transAxes)
            print(f"MISSING  {row.source_run_name} has no finite {attribute} history")
            continue
        _points(series, row, metric, values)
        ax.plot(np.arange(1, len(values) + 1), values, color=FORECAST, lw=2)
        if attribute == "validation_scores_":
            best_epoch = int(np.argmax(values)) + 1
            ax.scatter([best_epoch], [values[best_epoch - 1]], color=ACTUAL, label=f"Best epoch {best_epoch}")
            ax.legend(frameon=False)
        ax.set(xlabel="Epoch", ylabel=unit)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(f"MLP v{row.version:02d} · H=6 archived training history", fontsize=14)
    fig.supxlabel(
        f"Training n={n_train:,} before the internal split  |  {row.source_run_name}", fontsize=9, color=ACTUAL,
    )
    _show(fig, figures, "sales_mlp")
    return best_epoch


def _weekly_chart(ax, actual, predicted):
    weeks = np.arange(1, len(actual) + 1)
    ax.plot(weeks, actual, "o-", color=ACTUAL, label="Actual", lw=2)
    ax.plot(weeks, predicted, "s--", color=FORECAST, label="Predicted", lw=2)
    ax.set(xticks=weeks, xlabel="Calendar week from first observed sale")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)


def _forecast_charts(inputs, prediction, row, series, figures, cache):
    actual = inputs.val_y
    actual_totals, predicted_totals = actual.sum(axis=1), prediction.sum(axis=1)
    fig, (density, weekly) = plt.subplots(1, 2, figsize=(11.4, 4.6), layout="constrained")
    # Log1p keeps genuine zeros and the complete tail on the same readable scale.
    upper = max(actual_totals.max(), predicted_totals.max(), 1)
    limit = np.log1p(upper) + 0.16
    bins = density.hexbin(
        np.log1p(actual_totals), np.log1p(predicted_totals), gridsize=32, bins="log",
        mincnt=1, linewidths=0.2, cmap="viridis",
    )
    centers = np.maximum(0, np.expm1(bins.get_offsets()))
    _points(series, row, "validation_bin_actual_units", centers[:, 0])
    _points(series, row, "validation_bin_predicted_units", centers[:, 1])
    _points(series, row, "validation_bin_article_count", bins.get_array())
    fig.colorbar(bins, ax=density, label="Articles per bin", shrink=0.8)
    density.plot([0, limit], [0, limit], "--", color="#c04c20", lw=1.4, label="Equal totals")
    ticks = np.r_[0, 10 ** np.arange(int(np.log10(upper)) + 1)]
    for axis in (density.xaxis, density.yaxis):
        axis.set_ticks(np.log1p(ticks), labels=[f"{tick:,}" for tick in ticks])
    density.set(xlim=(-0.2, limit), ylim=(-0.2, limit), xlabel="Actual units", ylabel="Predicted units")
    density.set_title("Article totals on log(1 + units) axes", loc="left")
    density.legend(frameon=False, loc="upper left")
    observed, estimate = actual.mean(axis=0), prediction.mean(axis=0)
    _points(series, row, "validation_mean_actual_units", observed)
    _points(series, row, "validation_mean_predicted_units", estimate)
    _weekly_chart(weekly, observed, estimate)
    weekly.set_title("Mean weekly sales", loc="left")
    weekly.set_ylabel("Units per article")
    fig.suptitle(f"{row.model.upper()} v{row.version:02d} · H=6 validation · n={len(actual):,} articles", fontsize=14)
    fig.supxlabel(
        f"{row.source_run_name}  |  Zero weekly forecasts {(prediction == 0).sum():,}  |  "
        f"Maximum predicted total {predicted_totals.max():,.1f} units",
        fontsize=9, color=ACTUAL,
    )
    _show(fig, figures, "sales_validation")

    if len(actual) < 2:
        print("MISSING  Two distinct validation articles are required for local examples")
        return
    order = np.argsort(inputs.val_ids)
    high = order[np.argmax(predicted_totals[order])]
    other = order[order != high]
    zero = other[(actual[other] == 0).any(axis=1)]
    first = zero[0] if len(zero) else other[0]
    first_label = "First ID with a zero-sales week" if len(zero) else "First remaining ID"
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9), layout="constrained")
    for ax, index, label in zip(axes, (first, high), (first_label, "Largest predicted total"), strict=True):
        _weekly_chart(ax, actual[index], prediction[index])
        ax.set_title(f"{label} · {inputs.val_ids[index]}", fontsize=11, loc="left")
        ax.set_ylabel("Units sold")
    fig.suptitle(f"Two local H=6 validation examples · {row.source_run_name}", fontsize=13)
    _show(fig, cache, "sales_examples")


def _verify_predictions(models, rows, inputs, archive):
    predictions = {}
    for row in rows.loc[rows.best_in_family].itertuples():
        if row.model not in models:
            print(f"MISSING  Estimator for {row.source_run_name} is absent from the archived bundle")
            continue
        features = inputs.val_x
        if row.model == "category-mean":
            metadata = joblib.load(archive / "cache/features.joblib")["articles"]
            features = metadata.loc[inputs.val_ids, "product_group_name"]
        prediction = predict_sales(models[row.model], features)
        scores = sales_metrics(inputs.val_y, prediction)
        for metric, value in scores.items():
            if metric in rows and not np.isclose(value, getattr(row, metric), rtol=1e-6, atol=1e-5, equal_nan=True):
                raise ValueError(f"Replay differs from {row.source_run_name} on {metric}.")
        predictions[row.model] = prediction
    return predictions


def sales_report(experiment, *, save=True):
    """Display the H=6 sales archive and write only new retrospective outputs."""
    archive = experiment.archive
    output = experiment.repo / "reports/coldstart_h12"
    figures = output / "figures" if save else None
    cache = output / "cache" if save else None
    for source in ("sales_validation.csv", "horizon_decision.json", "frozen_selection.json", "experiment_plan.json"):
        if not (archive / source).is_file():
            print(f"MISSING  Required archive record {source} is absent")
            return
    plan = read_json(archive / "experiment_plan.json")
    frozen = read_json(archive / "frozen_selection.json")
    decision = read_json(archive / "horizon_decision.json")
    rows = pd.read_csv(archive / "sales_validation.csv")
    if frozen["horizon"] != 6 or decision["selected_horizon"] != 6 or not rows.horizon.eq(6).all():
        raise ValueError("The historical sales report requires the archived six-week cohort.")
    seed = plan["seed"]
    n_train, n_val = (decision["cohorts"][split]["used"] for split in ("train", "validation"))
    run_file = archive / "wandb_runs.json"
    runs = read_json(run_file) if run_file.is_file() else {}
    rows["source_run_name"] = [f"sales-{r.model}-h6-s{seed}-v{r.version:02d}" for r in rows.itertuples()]
    rows["source_run_id"] = [runs.get(name, {}).get("id") for name in rows.source_run_name]
    print(f"Archived H=6 · seed {seed} · train n={n_train:,} · validation n={n_val:,} · sales_validation.csv")
    for row in rows.itertuples():
        print(f"{row.source_run_name}  |  {row.params}", flush=True)
    if rows.source_run_id.isna().any():
        print("MISSING  Some archived runs have no local W&B source ID")
    path = archive / "artifacts/sales-validation.joblib"
    if not path.is_file():
        print(f"MISSING  No archived {path.name} was found")
        return
    digest = sha256(path)
    if digest != frozen["validation_artifact_sha256"]["sales"]:
        raise ValueError("The sales bundle failed its frozen SHA-256 check.")
    start = perf_counter()
    bundle = joblib.load(path)
    load_s = perf_counter() - start
    print(f"LOADED  H=6 · {path.name} · SHA-256 {digest} · shared load {load_s:.3f} s")
    if bundle["winner"] != frozen["sales"] or rows.loc[rows.selected, "model"].tolist() != [bundle["winner"]]:
        raise ValueError("Archived sales winner disagrees with the frozen selection.")
    pd.testing.assert_frame_equal(rows[bundle["metrics"].columns], bundle["metrics"], check_dtype=False)
    try:
        inputs = load_horizon_inputs(experiment.repo, archive, 6)
    except FileNotFoundError as exc:
        print(f"MISSING  Required H=6 cohort evidence {exc.filename} is absent")
        return
    for split, values, count in (("train", inputs.train_ids, n_train), ("validation", inputs.val_ids, n_val)):
        if len(values) != count or count != bundle["cohorts"][split]["used"]:
            raise ValueError(f"The H=6 {split} cohort size differs from the archived sales run.")
    with threadpool_limits(limits=plan["model_jobs"]):
        predictions = _verify_predictions(bundle["models"], rows, inputs, archive)
    rows["verified_replay"] = rows.best_in_family & rows.model.isin(predictions)
    rows["source"] = np.where(rows.verified_replay, "CSV + saved estimator", "CSV only")
    rows["fit_s"] = np.nan
    rows["load_s"] = np.where(rows.verified_replay, load_s, np.nan)
    rows["best_epoch"] = np.nan
    print("LOADED  The archive records combined fit, prediction and scoring time per run.")
    print("MISSING  The archive lacks fit-only durations and LightGBM round histories. It retains one estimator per family.")
    series = []
    _knn_chart(rows, n_val, series, figures)
    if "mlp" in predictions:
        mlp_row = rows.loc[rows.model.eq("mlp") & rows.verified_replay].iloc[0]
        estimator = bundle["models"]["mlp"].named_steps["mlpregressor"]
        best_epoch = _mlp_chart(estimator, mlp_row, n_train, series, figures)
        rows.loc[mlp_row.name, "best_epoch"] = best_epoch
    winner = rows.loc[rows.selected].iloc[0]
    if winner.model in predictions:
        _forecast_charts(inputs, predictions[winner.model], winner, series, figures, cache)

    print("H=6 training summary · load_s refers to one shared bundle load")
    summary = ["model", "version", "source", "runtime_seconds", "fit_s", "load_s", "iterations", "best_epoch"]
    display(rows[summary].round(3).fillna("N/A"))
    rows["abs_bias_total"] = rows.bias_total.abs()
    ranking = rows.sort_values(["wape_total_pct", "mae_total", "abs_bias_total"], ignore_index=True)
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    print("H=6 validation leaderboard · MAE and bias in units per article")
    columns = ["rank", "model", "version", "wape_total_pct", "mae_total", "bias_total", "fit_s", "runtime_seconds", "selected"]
    display(ranking[columns].round(3).fillna("N/A"))
    if save:
        cache.mkdir(parents=True, exist_ok=True)
        measures = pd.DataFrame(series, columns=["model", "version", "metric", "step", "value"])
        measures.to_csv(cache / "sales_series.csv", index=False)
        ranking.to_csv(output / "sales_leaderboard.csv", index=False)
