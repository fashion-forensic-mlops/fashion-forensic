"""Read the original W4 validation evidence and illustrate the saved models."""

import hashlib
import json
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from IPython.display import display

from coldstart.lifecycle import predict_survival, survival_medians

# SHA-256 of the shared transform and feature cache in the pre-review inventory.
_LIFE_FEATURES_SHA = "83f70e6da6f68f840fdf198ef8ed7fcbe4db68707fa80ee62e472fbecc602fd4"
_LIFE_LABELS = {
    "km": ("Global KM", "#627381", "--"),
    "km-category": ("Category KM", "#946642", ":"),
    "rsf": ("Survival forest", "#2455A6", "-"),
    "lgbm-hazard": ("LightGBM hazard", "#B74B3F", "-."),
    "neural-surv": ("Neural survival", "#006B5D", "-"),
}


def _life_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"MISSING archived {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _life_load(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"MISSING {path.name}. This report only reads saved evidence.")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name}. Loading stopped.")
        stream.seek(0)
        started = perf_counter()
        result = joblib.load(stream)
        elapsed = perf_counter() - started
    print(f"LOADED {path.name}  |  verified SHA-256 {digest}  |  load {elapsed:.3f} s")
    return result, elapsed


def _life_sources(archive, rows, attempt):
    runs = _life_json(archive / "wandb_runs.json")
    seed = _life_json(archive / "experiment_plan.json")["seed"]
    sources = []
    print("Archived W4 configuration  |  lifecycle-validation.joblib  |  validation")
    for row in rows.itertuples(index=False):
        version = int(attempt["replacement_version"]) if row.model == "rsf" else 1
        name = f"life-{row.model}-s{seed}-v{version:02d}"
        if name not in runs:
            raise ValueError(f"MISSING local source run {name}")
        run = runs[name]
        directory = archive / run["local_directory"].replace("\\", "/") / "files"
        config_file = directory / "config.yaml"
        if not config_file.is_file():
            raise FileNotFoundError(f"MISSING archived W&B configuration for {name}")
        config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
        summary = _life_json(directory / "wandb-summary.json")
        detail = config["model_details"]["value"]
        if (run["name"] != name or config["model"]["value"] != row.model
                or config["seed"]["value"] != seed or config["split"]["value"] != "validation"
                or config["confirmation_weeks"]["value"] != 4 or detail["n_train"] != row.n_train
                or not np.isclose(summary["val/c_index"], row.c_index)):
            raise ValueError(f"Inconsistent archived source evidence for {name}")
        params = dict(detail.get("parameters", {}))
        if "ordinal_feature_bins" in detail:
            params["ordinal_feature_bins"] = detail["ordinal_feature_bins"]
        print(f"{row.model} v{version:02d}  |  seed={seed}  |  train={row.n_train:,}  |  "
              f"validation={row.n_samples:,}  |  source={name} ({run['id']})\n"
              f"  {detail['library']} {detail['library_version']}  |  params={params}", flush=True)
        sources.append({"model": row.model, "version": version, "source_run_name": name,
                        "source_run_id": run["id"], "wandb_run_s": summary.get("_runtime")})
    return pd.DataFrame(sources)


def _life_summary(bundle, rows, sources, elapsed):
    details = bundle["model_details"]
    models = bundle["models"]
    iterations = {
        "rsf": len(models["rsf"]["estimator"].estimators_),
        "lgbm-hazard": models["lgbm-hazard"].booster_.current_iteration(),
        "neural-surv": details["neural-surv"]["epochs"],
    }
    board = rows.merge(sources, on="model", validate="one_to_one")
    saved = pd.DataFrame(bundle["metrics"]).set_index("model").loc[board.model]
    np.testing.assert_allclose(saved.c_index, board.c_index, rtol=1e-12)
    np.testing.assert_allclose([details[m]["fit_seconds"] for m in board.model], board.fit_seconds)
    if set(board.model) != set(_LIFE_LABELS) or set(board.model) != set(models):
        raise ValueError("MISSING completed lifecycle model or validation record")
    if any(details[r.model].get("version", 1) != r.version for r in board.itertuples()):
        raise ValueError("Saved lifecycle versions disagree with the recorded sources")
    board["baseline"] = board.model.isin(["km", "km-category"])
    board["metadata_required"] = board.model.eq("km-category")
    board["selected"] = board.model.eq(bundle["winner"])
    board["iterations"] = board.model.map(iterations).astype("Int64")
    board["best_epoch"] = board.model.map(lambda m: details[m].get("best_epoch")).astype("Int64")
    board["split"] = "validation"
    board["confirmation_weeks"] = 4
    summary = board[["model", "version", "source_run_id", "wandb_run_s", "fit_seconds",
                     "evaluation_seconds", "iterations", "best_epoch"]].copy()
    summary.insert(2, "status", "LOADED")
    summary["load_s"] = elapsed
    print("Training summary  |  archived W&B run, original fit and evaluation, current shared load (seconds)")
    print("W&B tracked results after training. The same bundle load time is shown on each row.")
    display(summary.round(4).astype(object).where(summary.notna(), "N/A"))
    cohorts = pd.DataFrame(bundle["cohorts"]).T
    print("W4 confirms an event after four complete zero-sales weeks following the last positive week.")
    print("Event age starts at the first zero week. Unconfirmed observations are right-censored.")
    print("The archive excluded products with less than seven observed days by the last full-week boundary.")
    display(cohorts[["exclusive_cutoff", "last_complete_week", "used", "events_used", "percent_censored_used"]])
    weeks = np.asarray(bundle["weeks"])
    if not np.array_equal(weeks, np.arange(1, board.grid_max_week.iloc[0] + 1)):
        raise ValueError("The archived validation grid and model support differ")
    print(f"Weekly survival grid  |  {weeks[0]}–{weeks[-1]} weeks  |  independent of the sales horizon")
    print("C-index uses the negative sum of S(t) over the same weeks for every model.")
    neural = details["neural-surv"]
    hazard = details["lgbm-hazard"]
    print(f"LightGBM hazard  |  {hazard['at_risk_rows']:,} at-risk training intervals  |  "
          f"final validation C-index {saved.loc['lgbm-hazard', 'c_index']:.6f}")
    if not models["lgbm-hazard"].evals_result_:
        print("MISSING binary log-loss history. The archived fit recorded no per-round evaluation sets.")
    print(f"Neural survival  |  {neural['device']}  |  best epoch {neural['best_epoch']} of {neural['epochs']}  |  "
          f"best validation masked loss {neural['validation_loss']:.6f} per article")
    if "history" not in neural and "history" not in models["neural-surv"]:
        print("MISSING epoch-by-epoch losses. The saved checkpoint retains the best validation loss only.")
    board = board.sort_values("c_index", ascending=False).reset_index(drop=True)
    board.insert(0, "rank", np.arange(1, len(board) + 1))
    print("Lifecycle leaderboard  |  validation C-index, higher is better  |  category KM requires metadata")
    display(board[["rank", "model", "version", "baseline", "selected", "c_index", "fit_seconds",
                   "n_samples", "comparable_pairs", "source_run_id"]].round(6))
    return board


def _life_curves(bundle, cache, board):
    articles = cache["articles"]
    cohort = bundle["cohorts"]["validation"]
    validation = articles.loc[articles["split"].eq("validation")]
    # Seven days of follow-up at the closing Monday require first sale by the preceding Monday.
    eligible = validation.loc[pd.to_datetime(validation.first_sale_date) <= pd.Timestamp(cohort["last_complete_week"])]
    if not eligible.index.is_unique or len(eligible) != cohort["used"] or not len(eligible):
        raise ValueError("Cached validation dates disagree with the saved lifecycle cohort")
    article = eligible.sort_index().iloc[0]
    x = cache["x"].loc[[article.name]].to_numpy()
    print(f"Shared validation example  |  first eligible ID in sorted order {article.name}  |  "
          f"first observed sale {pd.Timestamp(article.first_sale_date).date()}")
    curves = {}
    for model in board.model:
        values = predict_survival(bundle, x, model, categories=[article.product_group_name])
        median = survival_medians(values, bundle["weeks"])[0]
        curves[model] = (values[0], median)
    return curves


def _life_charts(board, weeks, curves, figures):
    figures.mkdir(parents=True, exist_ok=True)
    rows = list(board.itertuples(index=False))
    names = [f"{_LIFE_LABELS[r.model][0]} v{r.version:02d}  ·  {r.source_run_id}" for r in rows]
    fig, ax = plt.subplots(figsize=(11, 4.4), layout="constrained")
    fig.suptitle("Lifecycle ranking by validation C-index", fontsize=16, weight="bold", color="#142D43")
    ax.set_title(f"W4   |   {rows[0].n_samples:,} articles   |   {rows[0].comparable_pairs:,} comparable pairs   "
                 f"|   weeks {weeks[0]}–{weeks[-1]}   |   source run IDs by model", fontsize=10, pad=14)
    ax.axvline(0.5, color="#82909B", linestyle="--", linewidth=1.2)
    for position, row in enumerate(rows):
        color = _LIFE_LABELS[row.model][1]
        ax.scatter(row.c_index, position, s=80, color=color, zorder=3)
        ax.annotate(f"{row.c_index:.4f}", (row.c_index, position), xytext=(10, 0),
                    textcoords="offset points", va="center", color=color, weight="bold")
    ax.set_yticks(range(len(rows)), names)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(min(0.48, board.c_index.min() - 0.02), board.c_index.max() + 0.032)
    ax.set_xlabel("Concordance index (unitless, higher is better)")
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", alpha=0.2)
    ax.tick_params(length=0, pad=8)
    fig.savefig(figures / "lifecycle_c_index.png", dpi=165, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5.3), layout="constrained")
    fig.suptitle("Survival estimates for one validation article", fontsize=16, weight="bold", color="#142D43")
    ax.set_title(f"W4   |   n = 1   |   weekly grid {weeks[0]}–{weeks[-1]}   |   first crossing of S(t) ≤ 0.5",
                 fontsize=10, pad=14)
    ax.axhline(0.5, linestyle="--", linewidth=1.2, color="#657587", zorder=1)
    for row, name in zip(rows, names, strict=True):
        values, median = curves[row.model]
        _, color, style = _LIFE_LABELS[row.model]
        median_label = f"{median} weeks" if median is not None else f">{weeks[-1]} weeks"
        ax.step(weeks, values, where="post", color=color, linestyle=style, linewidth=2.1,
                label=f"{name}\nMedian {median_label}")
        if median is not None:
            index = np.searchsorted(weeks, median)
            ax.scatter(median, values[index], s=48, color=color, edgecolor="white", zorder=4)
    ax.set(xlim=(weeks[0], weeks[-1]), ylim=(0, 1), xlabel="Weeks since first observed sale",
           ylabel="Survival probability S(t)")
    ax.set_xticks(np.linspace(weeks[0], weeks[-1], 6, dtype=int))
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.15)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False,
              fontsize=9, labelspacing=1.3, title="Model version and source run ID")
    fig.savefig(figures / "lifecycle_survival.png", dpi=165, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(fig)


def life_report(experiment):
    """Display the archived validation study and save its numeric review in the H12 directory."""
    archive = experiment.archive
    output = experiment.repo / "reports/coldstart_h12"
    frozen = _life_json(archive / "frozen_selection.json")
    attempt = _life_json(archive / "rsf_attempt.json")
    rows = pd.read_csv(archive / "lifecycle_validation.csv")
    sources = _life_sources(archive, rows, attempt)
    print(f"RSF v{attempt['attempted_version']:02d}  |  {attempt['status']}  |  {attempt['reason']}.")
    print(f"MISSING v01 score. RSF v{attempt['replacement_version']:02d} used "
          f"{attempt['replacement_ordinal_quantile_bins']} ordinal quantile bins and "
          f"{attempt['n_estimators']} trees. Only one configuration completed.")
    bundle, elapsed = _life_load(archive / "artifacts/lifecycle-validation.joblib",
                                 frozen["validation_artifact_sha256"]["lifecycle"])
    if bundle["winner"] != frozen["lifecycle"]:
        raise ValueError("The validation winner differs from the frozen selection")
    board = _life_summary(bundle, rows, sources, elapsed)
    cache, _ = _life_load(archive / "cache/features.joblib", _LIFE_FEATURES_SHA)
    curves = _life_curves(bundle, cache, board)
    weeks = bundle["weeks"]
    measurements = []
    for row in board.itertuples(index=False):
        measurements.append((row.model, row.version, "validation_c_index_by_version", row.version, row.c_index))
        for week, probability in zip(weeks, curves[row.model][0], strict=True):
            measurements.append((row.model, row.version, "survival_probability", int(week), float(probability)))
        if row.model == "neural-surv":
            detail = bundle["model_details"][row.model]
            measurements.append((row.model, row.version, "best_validation_loss",
                                 detail["best_epoch"], detail["validation_loss"]))
    series = pd.DataFrame(measurements, columns=["model", "version", "metric", "step", "value"])
    (output / "cache").mkdir(parents=True, exist_ok=True)
    board.to_csv(output / "lifecycle_leaderboard.csv", index=False)
    series.to_csv(output / "cache/life_series.csv", index=False)
    _life_charts(board, weeks, curves, output / "figures")
    return board
