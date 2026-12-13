"""Read the archived H=6 evidence and demonstrate a fixed validation image locally."""

import json
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from .experiment import read_json
from .similarity import ProductPredictor, open_reference_image, validate_date

QUERY_ID = "0289834016"


def validation_query(experiment):
    """Return a detached PIL image and its verified first observed sale date."""
    cache = Path(experiment.archive) / "cache"
    query = read_json(cache / "similarity_query.json")
    if query["query_article"] != QUERY_ID:
        raise ValueError("The archived validation example has changed.")
    saved = joblib.load(cache / "features.joblib")
    articles = saved["articles"]
    if not articles.index.is_unique or not articles.index.equals(saved["x"].index):
        raise ValueError("Validation feature rows do not align with the archived article IDs.")
    row = articles.loc[QUERY_ID]
    observed = pd.Timestamp(row["first_sale_date"]).date()
    record = {**query["query_image"], "article_id": QUERY_ID}
    if row["split"] != "validation" or observed != validate_date(record["first_sale_date"]):
        raise ValueError("The example is outside validation or has an inconsistent first sale date.")
    with open_reference_image(record, experiment.raw, experiment.repo) as image:
        return QUERY_ID, image.convert("RGB").copy(), observed.isoformat()


def _run_record(runs, prefix):
    matches = [record for name, record in runs.items() if name.startswith(prefix)]
    if not matches:
        raise FileNotFoundError(f"No archived run for {prefix}.")
    if len(matches) != 1:
        raise ValueError(f"Expected one source run for {prefix}, found {len(matches)}.")
    return matches[0]


def _describe_archive(archive):
    frozen = read_json(archive / "frozen_selection.json")
    plan = read_json(archive / "experiment_plan.json")
    runs = read_json(archive / "wandb_runs.json")
    counts = read_json(archive / "horizon_decision.json")["cohorts"]
    retrieval = read_json(archive / "similarity_validation.json")
    sales = pd.read_csv(archive / "sales_validation.csv")
    choice = sales.loc[sales["selected"] & sales["model"].eq(frozen["sales"])]
    if len(choice) != 1 or int(choice.iloc[0]["horizon"]) != frozen["horizon"]:
        raise ValueError("The sales validation evidence does not match the frozen candidate.")
    sales_row = choice.iloc[0]
    seed, horizon = plan["seed"], frozen["horizon"]
    sales_name = f"sales-{frozen['sales']}-h{horizon}-s{seed}-v{int(sales_row['version']):02d}"
    lifecycle = _run_record(runs, f"life-{frozen['lifecycle']}-s{seed}-v")
    similar = _run_record(runs, f"similar-resnet18-top{plan['similarity']['top_k']}-v")
    life_cfg = archive / lifecycle["local_directory"].replace("\\", "/") / "files/config.yaml"
    details = {}
    if life_cfg.is_file():
        details = yaml.safe_load(life_cfg.read_text(encoding="utf-8"))["model_details"]["value"]
    else:
        print("MISSING  Local lifecycle run configuration. Archived model parameters are unavailable.")
    life_metrics = pd.read_csv(archive / "lifecycle_validation.csv").set_index("model").loc[frozen["lifecycle"]]
    print(f"Archived candidate.joblib  |  H={horizon}  |  seed {seed}  |  one validation image")
    print(f"{sales_name}  |  run {runs[sales_name]['id']}  |  train n={counts['train']['used']:,}"
          f"  |  validation n={counts['validation']['used']:,}  |  {sales_row['params']}")
    print(f"{lifecycle['name']}  |  run {lifecycle['id']}  |  train n={int(life_metrics['n_train']):,}"
          f"  |  validation n={int(life_metrics['n_samples']):,}  |  W{plan['lifecycle']['confirmation_weeks']}"
          f"  |  {json.dumps(details.get('parameters', 'N/A'))}")
    print(f"{similar['name']}  |  run {similar['id']}  |  train catalog n={retrieval['reference_articles']:,}"
          f"  |  validation n={retrieval['queries']:,}  |  cosine, top {plan['similarity']['top_k']}")
    iterations = int(sales_row["iterations"]) if pd.notna(sales_row.get("iterations")) else "N/A"
    print(f"Original sales run {sales_row['runtime_seconds']:.2f} s, {iterations} iterations"
          f"  |  lifecycle fit {life_metrics['fit_seconds']:.2f} s, best epoch {details.get('best_epoch', 'N/A')}"
          f"  |  similarity run {retrieval['runtime_seconds']:.2f} s", flush=True)
    return frozen, similar


def _show_archived_metrics(archive, frozen):
    path = archive / "test_results.json"
    if not path.is_file():
        print("MISSING  test_results.json is absent. Archived test metrics are unavailable.")
        return
    snapshot = read_json(path)
    print("LOADED  Archived test_results.json")
    for task, metric in (("sales", "wape_total_pct"), ("lifecycle", "c_index")):
        record = next((row for row in snapshot.get(task, []) if row.get("model") == frozen[task]), {})
        if record.get(metric) is None:
            print(f"MISSING  No archived {metric} for {frozen[task]}.")
        else:
            print(f"{frozen[task]}  |  archived {metric} = {record[metric]:.5f}")


def _check_matches(similarity, article_id, date):
    matches = similarity["matches"]
    ids = [row["article_id"] for row in matches]
    if len(ids) > 5 or len(set(ids)) != len(ids) or article_id in ids:
        raise ValueError("Expected at most five distinct earlier products, excluding the query.")
    if any(validate_date(row["first_sale_date"]) >= validate_date(date) for row in matches):
        raise ValueError("Every reference product must predate the query.")
    scores = np.asarray([row["cosine_similarity"] for row in matches], dtype=float)
    if not np.isfinite(scores).all() or np.any(abs(scores) > 1) or np.any(np.diff(scores) > 0):
        raise ValueError("Cosine similarities must be finite, bounded and sorted from highest to lowest.")
    score = similarity["visual_redundancy_score"]
    if len(scores):
        if score is None or not 0 <= score <= 100 or not np.isclose(score, 100 * np.clip(scores.mean(), 0, 1)):
            raise ValueError("Visual redundancy must equal the clipped mean similarity on a 0–100 scale.")
    elif score is not None:
        raise ValueError("An empty catalog must return a null score.")


def _similarity_panel(experiment, query, similarity, source, eligible, horizon):
    article_id, image, first_date = query
    matches = similarity["matches"]
    entries = [(image, article_id, first_date, None)]
    for row in matches:
        with open_reference_image(row, experiment.raw, experiment.repo) as reference:
            entries.append((reference.convert("RGB").copy(), row["article_id"], row["first_sale_date"],
                            row["cosine_similarity"]))

    navy, teal, muted = "#142E44", "#006B63", "#445C70"
    score = similarity["visual_redundancy_score"]
    label = "N/A" if score is None else f"{score:.2f} / 100"
    figure = plt.figure(figsize=(12.8, 8.8), facecolor="#F2F5F6")
    figure.text(.035, .936, "Earlier products closest to the validation image", fontsize=20,
                color=navy, weight="bold")
    figure.text(.965, .94, f"Visual redundancy   {label}", fontsize=13, color=teal, weight="bold", ha="right")
    figure.text(.035, .892, f"Validation n=1     |     Earlier train images n={eligible:,}     |     "
                f"Matches {len(matches)}     |     Archived sales forecast H={horizon} weeks", fontsize=11, color=muted)
    for index, (photo, item_id, date, cosine) in enumerate(entries):
        left = .035 + (index % 3) * .315
        bottom = .478 - (index // 3) * .398
        card = figure.add_axes([left, bottom, .301, .374], facecolor="white")
        card.set_xticks([])
        card.set_yticks([])
        for spine in card.spines.values():
            spine.set_color(teal if index == 0 else "#DAE1E5")
            spine.set_linewidth(1.7 if index == 0 else .85)
        title = "Validation input" if index == 0 else f"Match {index}"
        card.text(.05, .91, title, color=teal if index == 0 else navy, weight="bold", fontsize=12)
        if cosine is not None:
            card.text(.95, .91, f"Cosine  {cosine:.4f}", ha="right", color=teal, fontsize=11)
        canvas = card.inset_axes([.04, .145, .92, .723])
        canvas.imshow(photo)
        canvas.set_axis_off()
        card.text(.05, .056, item_id, color=navy, weight="bold", fontsize=11)
        card.text(.95, .056, date, ha="right", color=muted, fontsize=11)
    figure.text(.035, .032, f"ResNet-18 IMAGENET1K_V1     |     {source['name']}     |     Run {source['id']}",
                color=muted, fontsize=10)
    figure.text(.965, .032, "Dates show first observed sales.", color=muted, fontsize=10, ha="right")
    destination = Path(experiment.repo) / "reports/coldstart_h12/figures/similarity_local.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160, facecolor=figure.get_facecolor())
    plt.show()
    plt.close(figure)


def demo_report(experiment):
    """Display archived evidence and run only the two-input validation prediction."""
    archive = Path(experiment.archive)
    try:
        frozen, source = _describe_archive(archive)
        _show_archived_metrics(archive, frozen)
        started = perf_counter()
        query = validation_query(experiment)
        predictor = ProductPredictor(archive, experiment.repo)
    except FileNotFoundError as exc:
        print(f"MISSING  Local demo evidence unavailable. {exc}")
        return None
    print(f"LOADED  Archived H={frozen['horizon']} candidates and local ResNet-18 catalog"
          f"  |  current load {perf_counter() - started:.2f} s")
    article_id, image, first_date = query
    result = predictor.predict_product(image, first_date)
    sales, life, similarity = result["sales"], result["lifecycle"], result["similarity"]
    if sales["model"] != frozen["sales"] or life["model"] != frozen["lifecycle"]:
        raise ValueError("The loaded artifacts differ from the archived selection.")
    units = np.asarray(sales["weekly_units"])
    if (units.shape != (frozen["horizon"],) or not np.isfinite(units).all()
            or np.any(units < 0) or not np.isclose(units.sum(), sales["total_units"])):
        raise ValueError("Invalid weekly forecast or inconsistent archived forecast horizon.")
    _check_matches(similarity, article_id, first_date)
    median = life["median_weeks"]
    duration = str(median) if median is not None else f"more than {life['beyond_week']}"
    print(f"Validation image {article_id}  |  first observed sale {first_date}")
    print(f"Weekly units {np.round(units, 3).tolist()}  |  total {sales['total_units']:.3f} units")
    print(f"Estimated sales duration {duration} weeks  |  {len(similarity['matches'])} earlier matches")
    eligible = int(np.count_nonzero(predictor.catalog.dates < np.datetime64(first_date, "D")))
    _similarity_panel(experiment, query, similarity, source, eligible, frozen["horizon"])
    return result
