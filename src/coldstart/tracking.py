"""Store one W&B run per evaluated configuration."""

import hashlib
import json
import math
import os
import re
import socket
from contextlib import contextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from wandb.errors import Error as WandbError

from .experiment import read_json, write_json


def valid_rows(frame):
    return frame.astype(object).where(pd.notna(frame), None).to_dict("records")


def log_numeric(run, prefix, values):
    run.log({
        f"{prefix}/{key}": value for key, value in values.items()
        if type(value) in (int, float) and math.isfinite(value)
    })


def mode_for(config):
    mode = os.environ.get("WANDB_MODE", config["mode"])
    if mode not in {"auto", "online", "offline"}:
        raise ValueError("W&B mode must be auto, online or offline")
    if mode != "auto":
        return mode, None
    try:
        socket.getaddrinfo("api.wandb.ai", 443)
    except OSError:
        return "offline", "api.wandb.ai DNS unavailable"
    return "online", None


def _horizon_name(horizons, seed, version):
    """Keep sparse study names and distinguish an exhaustive range."""
    if (not horizons or any(type(n) is not int or n < 1 for n in horizons)
            or horizons != sorted(set(horizons))):
        raise ValueError("Horizon candidates must be unique, ascending positive integers")
    if len(horizons) > 1 and horizons == list(range(horizons[0], horizons[-1] + 1)):
        label = f"{horizons[0]:02d}-{horizons[-1]:02d}"
    else:
        label = "-".join(map(str, horizons))
    return f"horizon-lgbm-h{label}-s{seed}-v{version:02d}"


def _horizon_data(experiment):
    """Select only aggregate metrics, public parameters and source fingerprints."""
    output = Path(experiment.output)
    sales = experiment.config["sales"]
    horizons = sales["horizon_candidates"]
    decision = read_json(output / "horizon_decision.json")
    provenance = decision["provenance"]
    features = {key: provenance[key] for key in ("git_sha", "dvc_lock_sha256", "feature_sha256", "cache_key")}
    if any(not re.fullmatch(r"[a-zA-Z0-9_-]{7,128}", value) for value in features.values()):
        raise ValueError("Expected public source fingerprints in horizon provenance")
    if provenance["seed"] != experiment.seed:
        raise ValueError("Horizon seed differs from its saved provenance")
    parameters = {
        **features,
        "parameters": json.loads(pd.read_csv(output / "weekly_fits.csv").params.iloc[0]),
        "seed": experiment.seed,
        "feature_set": "ResNet18 IMAGENET1K_V1 PCA and cyclic dates",
        "pca_components": experiment.config["pca_components"],
        "model": "lgbm", "n_estimators": 60, "horizons": horizons,
        "selected_horizon": int(decision["selected_horizon"]),
        "minimum_horizon": int(decision["minimum_horizon"]),
        "runtime_seconds": float(decision["runtime_seconds"]),
        "split": "validation", "bootstrap_samples": int(sales["bootstrap_samples"]),
        "wape_tolerance_pp": float(sales["wape_tolerance_pp"]),
        "cohorts": {
            split: {key: int(decision["cohorts"][split][key]) for key in ("used", "product_groups")}
            for split in ("train", "validation")
        },
    }
    comparison = pd.read_csv(output / "horizon_validation.csv")
    # Explicitly drop free text, identifiers, paths and any non-metric columns.
    numeric = comparison.select_dtypes(include=["number", "bool"])
    metrics = numeric.filter(regex=(
        r"^(horizon|wape.*|mae.*|bias.*|baseline_.*|gain_.*|gap_.*|bootstrap_.*|"
        r"selected|beats_baseline|eligible|n_train|n_validation|is_minimum|within_tolerance)$"
    ))
    if metrics["horizon"].tolist() != horizons or parameters["selected_horizon"] not in horizons:
        raise ValueError("Saved metrics do not match the configured horizon study")
    columns = ["week", "round", "train_mae", "validation_mae"]
    history = pd.read_csv(output / "weekly_history.csv", usecols=columns)[columns].apply(pd.to_numeric, errors="raise")
    expected = pd.MultiIndex.from_product([range(1, max(horizons) + 1), range(1, parameters["n_estimators"] + 1)])
    recorded = pd.MultiIndex.from_frame(history[["week", "round"]])
    if not recorded.sort_values().equals(expected) or not np.isfinite(history.to_numpy()).all():
        raise ValueError("Expected one finite training and validation MAE per target week and boosting round")
    return parameters, metrics, history


def _log_horizon_curves(wandb, run, parameters, comparison, history):
    run.define_metric("horizon")
    run.define_metric("horizon_metrics/*", step_metric="horizon")
    rows = valid_rows(comparison)
    for row in rows:
        point = {f"horizon_metrics/{key}": value for key, value in row.items()
                 if key != "horizon" and type(value) in (float, int) and math.isfinite(value)}
        run.log({"horizon": row["horizon"], **point})
    run.define_metric("boosting_round")
    for split in ("train", "validation"):
        run.define_metric(f"{split}/*", step_metric="boosting_round")
    for iteration, samples in history.groupby("round", sort=True):
        curves = {"boosting_round": int(iteration)}
        for row in samples.itertuples(index=False):
            curves[f"train/mae_week_{int(row.week):02d}"] = float(row.train_mae)
            curves[f"validation/mae_week_{int(row.week):02d}"] = float(row.validation_mae)
        run.log(curves)
    selected = next(row for row in rows if row["horizon"] == parameters["selected_horizon"])
    log_numeric(run, "val", selected)
    run.log({
        "val/comparison": wandb.Table(columns=list(comparison.columns), data=[list(row.values()) for row in rows]),
        "training/weekly_history": wandb.Table(dataframe=history),
    })


def _aggregate_figures(figures):
    """Read only explicitly selected aggregate charts and strip filename and PNG metadata."""
    from PIL import Image

    clean = {}
    for name, source in (figures or {}).items():
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", name):
            raise ValueError("Use a short, path-free chart name")
        with Image.open(source, formats=["PNG"]) as chart:
            clean[name] = Image.fromarray(np.asarray(chart.convert("RGB")).copy())
    return clean


@contextmanager
def _local_tracking(output):
    """Keep the SDK's cache and staging files in the new report directory."""
    directory = output / "wandb"
    paths = {
        "WANDB_CACHE_DIR": directory / "cache",
        "WANDB_DATA_DIR": directory / "staging",
        "WANDB_ARTIFACT_DIR": directory / "downloaded-artifacts",
    }
    original = {key: os.environ.get(key) for key in paths}
    try:
        for key, path in paths.items():
            path.mkdir(parents=True, exist_ok=True)
            os.environ[key] = str(path)
        yield directory
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def track_horizon(experiment, *, figures=None):
    """Publish an independent validation study, with no model, demo or held-out dependencies."""
    name = _horizon_name(experiment.config["sales"]["horizon_candidates"], experiment.seed, 2)
    parameters, comparison, history = _horizon_data(experiment)

    def log_study(wandb, run):
        _log_horizon_curves(wandb, run, parameters, comparison, history)

    return _publish(experiment, "horizon-analysis", name, parameters, figures, log_study)


def _report_sources(group, source_run_ids):
    if group == "sales-forecasting":
        pattern = r"sales-(mean|category-mean|lgbm|knn|mlp)-h6-s42-v(\d+)"
    elif group == "product-lifecycle":
        pattern = r"life-(km|km-category|rsf|lgbm-hazard|neural-surv)-s42-v(\d+)"
    else:
        raise ValueError("Only archived sales and lifecycle groups support these reports")
    sources = []
    for name, run_id in sorted(source_run_ids.items()):
        match = re.fullmatch(pattern, name)
        if not match or not re.fullmatch(r"[a-zA-Z0-9_-]{4,64}", run_id):
            raise ValueError("Expected a verified source run name and ID for this group")
        sources.append({
            "model": match[1], "version": int(match[2]), "source_version": f"v{match[2]}",
            "source_run_id": run_id, "source_run_name": name,
        })
    if not sources or len({row["source_run_id"] for row in sources}) != len(sources):
        raise ValueError("Supply distinct source runs for the retrospective report")
    return pd.DataFrame(sources)


def track_reports(experiment, group, figures, source_run_ids, *, series=None):
    """Create a new report from verified run IDs and measured aggregate values only."""
    sources = _report_sources(group, source_run_ids)
    task = "sales-h6" if group == "sales-forecasting" else "life-w4"
    name = f"report-{task}-s{experiment.seed}-v01"
    parameters = {
        "seed": experiment.seed, "report_type": "retrospective",
        "source_run_id": dict(sorted(source_run_ids.items())),
        "source_version": dict(zip(sources["source_run_name"], sources["source_version"], strict=True)),
    }
    columns = ["model", "version", "metric", "step", "value"]
    data = pd.DataFrame(columns=columns) if series is None else pd.DataFrame(series).loc[:, columns].copy()
    if not data.empty:
        data["version"] = pd.to_numeric(data["version"].astype(str).str.removeprefix("v"), errors="raise")
        data[["step", "value"]] = data[["step", "value"]].apply(pd.to_numeric, errors="raise")
        if not np.isfinite(data[["step", "value"]].to_numpy()).all():
            raise ValueError("Only finite measured report points can be uploaded")
        if not data["metric"].astype("string").str.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}").fillna(False).all():
            raise ValueError("Use a path-free name for each aggregate metric")
        data = data.merge(sources, how="left", on=["model", "version"], validate="many_to_one")
        if data["source_run_id"].isna().any():
            raise ValueError("Every report metric must point to its original run and version")
        data = data.sort_values(["model", "version", "metric", "step"]).reset_index(drop=True)
    parameters["series_sha256"] = hashlib.sha256(data.to_json(orient="records", double_precision=15).encode()).hexdigest()

    def log_report(wandb, run):
        run.log({"report/sources": wandb.Table(dataframe=sources)})
        if data.empty:
            return
        run.log({"report/measurements": wandb.Table(dataframe=data)})
        # Different metrics can use age, epoch or boosting round. Retain their original steps.
        keys = ["model", "source_version", "metric"]
        run.define_metric("source_step")
        run.define_metric("curves/*", step_metric="source_step")
        curves = data.loc[~data.metric.str.startswith("validation_bin_")]
        for step, points in curves.groupby("step", sort=True):
            unique = points.loc[~points.duplicated(keys, keep=False)]
            if not unique.empty:
                run.log({"source_step": step, **{
                    f"curves/{r.model}_{r.source_version}_{r.metric}": float(r.value)
                    for r in unique.itertuples(index=False)
                }})

    return _publish(experiment, group, name, parameters, figures, log_report)


def _publish(experiment, group, name, parameters, figures, log_measurements):
    """Never overwrite or resume a previous run, even after a partial local write."""
    import wandb

    output = Path(experiment.output).resolve()
    if output.name == "coldstart":
        raise ValueError("Use a separate output directory for new runs")
    config = experiment.config["wandb"]
    target = f"{config['entity']}/{config['project']}"
    path = output / "wandb_runs.json"
    records = read_json(path) if path.exists() else {}
    previous = records.get(name, {})
    # The stable ID also protects a retry after a crash between online finish and the local write.
    run_id = previous.get("id") or hashlib.sha256(f"{target}/{name}".encode()).hexdigest()[:16]
    mode, fallback = mode_for(config)
    if mode == "online":
        try:
            api = wandb.Api(timeout=20)
            matches = list(api.runs(target, filters={"$or": [{"name": run_id}, {"displayName": name}]}, lazy=False))
        except (WandbError, OSError, ValueError) as exc:
            mode, fallback = "offline", f"server lookup unavailable ({type(exc).__name__})"
        else:
            if len(matches) > 1:
                raise RuntimeError("Multiple server runs match the requested identity")
            if matches:
                existing = matches[0]
                identity = ("cache_key", "seed", "horizons") if group == "horizon-analysis" else (
                    "source_run_id", "series_sha256", "seed",
                )
                if (existing.name != name or existing.group != group
                        or (previous.get("id") and existing.id != previous["id"])
                        or any(existing.config.get(key) != parameters[key] for key in identity)):
                    raise RuntimeError("A different server run already uses this identity")
                records[name] = {
                    **previous, "id": existing.id, "name": name, "mode": "online",
                    "url": existing.url, "server_state": existing.state, "fallback": None,
                    "sync_status": "online" if existing.state == "finished" else "incomplete",
                }
                write_json(path, records)
                return records
    if previous:
        # A pending offline run must be synced by ID, never recreated.
        if previous.get("mode") == "online":
            records[name] = {**previous, "sync_status": "unverified", "fallback": fallback or "server lookup returned no match"}
            write_json(path, records)
        return records
    images = _aggregate_figures(figures)
    if wandb.run is not None:
        raise RuntimeError("Finish the active W&B run before logging this separate study")
    settings = wandb.Settings(
        init_timeout=30, console="off", disable_git=True, disable_code=True, save_code=False,
        disable_job_creation=True, x_disable_meta=True, x_disable_stats=True, x_disable_machine_info=True,
    )
    with _local_tracking(output) as local_dir, wandb.init(
        id=run_id, name=name, entity=config["entity"], project=config["project"],
        group=group, job_type=group, config=parameters, mode=mode, dir=str(local_dir),
        settings=settings, resume="never" if mode == "online" else None,
    ) as run:
        log_measurements(wandb, run)
        if images:
            run.log({f"figures/{key}": wandb.Image(image) for key, image in images.items()})
        record = {
            "id": run.id, "name": name, "mode": mode,
            "local_directory": str(Path(run.dir).parent.relative_to(output)),
            "sync_status": "pending" if mode == "offline" else "awaiting_verification",
            "url": run.url if mode == "online" else None, "fallback": fallback,
        }
    if mode == "online":
        try:
            confirmed = api.run(f"{target}/{record['id']}")
            record["server_state"] = confirmed.state
            if confirmed.state == "finished":
                record["sync_status"] = "online"
        except (WandbError, OSError, ValueError) as exc:
            record["fallback"] = f"server verification unavailable ({type(exc).__name__})"
    records[name] = record
    write_json(path, records)
    return records


def track(experiment):
    if experiment.validation_only:
        return track_horizon(experiment)
    experiment._guard_legacy_write()
    import wandb

    output = experiment.output
    path = output / "wandb_runs.json"
    records = read_json(path) if path.exists() else {}
    audit = read_json(output / "audit.json")
    decision = read_json(output / "horizon_decision.json")
    freeze = read_json(output / "frozen_selection.json")
    test = read_json(output / "test_results.json")
    schema_path = experiment.artifacts / "input_output_schema.json"
    write_json(schema_path, {
        "input": {"image": "local path or PIL image", "first_sale_date": "YYYY-MM-DD"},
        "outputs": ["sales", "lifecycle", "similarity"],
        "forecast_horizon": freeze["horizon"],
        "feature_names": [f"image_pca_{i + 1}" for i in range(experiment.config["pca_components"])]
        + ["iso_week_sin", "iso_week_cos", "weekday_sin", "weekday_cos"],
        "image_features": audit["image_audit"]["encoder"],
    })
    local_dir = output / "wandb"
    local_dir.mkdir(exist_ok=True)
    for var, folder in {
        "WANDB_CACHE_DIR": "cache", "WANDB_CONFIG_DIR": "config",
        "WANDB_DATA_DIR": "staging", "WANDB_ARTIFACT_DIR": "downloaded-artifacts",
    }.items():
        destination = local_dir / folder
        destination.mkdir(exist_ok=True)
        os.environ[var] = str(destination)

    config = experiment.config["wandb"]
    mode, fallback = mode_for(config)
    lifecycle = joblib.load(experiment.artifacts / "lifecycle-validation.joblib")
    sales = joblib.load(experiment.artifacts / "sales-validation.joblib")
    shared = {
        "seed": experiment.seed, "feature_set": "ResNet18 IMAGENET1K_V1 PCA and cyclic dates",
        "git_sha": audit["preparation"]["data"]["git_sha"],
        "dvc_lock_sha256": audit["preparation"]["data"]["dvc_lock_sha256"],
        "dvc_outputs": audit["preparation"]["data"]["outputs"],
    }

    def log_run(name, group, parameters, rows, *, single=None, candidate=False, task=None):
        nonlocal mode, fallback
        if name in records:
            return
        settings = wandb.Settings(init_timeout=15, console="off", disable_git=True, disable_code=True)
        kwargs = {
            "entity": config["entity"], "project": config["project"], "group": group,
            "name": name, "job_type": group, "config": {**shared, **parameters}, "dir": str(local_dir), "settings": settings,
        }
        try:
            run = wandb.init(mode=mode, **kwargs)
        except (WandbError, OSError) as exc:
            if mode != "online":
                raise
            mode, fallback = "offline", f"online init failed ({type(exc).__name__})"
            run = wandb.init(mode=mode, **kwargs)
        with run:
            if rows:
                columns = list(rows[0])
                run.log({"val/comparison": wandb.Table(columns=columns, data=[
                    [row[key] if not isinstance(row[key], dict) else json.dumps(row[key]) for key in columns]
                    for row in rows
                ])})
            if single is not None:
                log_numeric(run, "val", single)
            if task:
                matching = next((row for row in test[task] if row["model"] == parameters["model"]), None)
                if matching:
                    log_numeric(run, "test", matching)
            if candidate:
                artifact = wandb.Artifact(f"fashion-forensic-coldstart-{task}", type="model")
                model_file = experiment.artifacts / f"{task}-candidate.joblib"
                artifact.add_file(str(model_file))
                artifact.add_file(str(schema_path))
                artifact.add_file(str(experiment.config_path), name="coldstart.yaml")
                run.log_artifact(artifact, aliases=["candidate"])
            record = {
                "id": run.id, "name": name, "mode": mode,
                "local_directory": str(Path(run.dir).parent.relative_to(output)),
                "sync_status": "pending" if mode == "offline" else "online",
                "fallback": fallback,
                "url": run.url if mode == "online" else None,
            }
        records[name] = record
        write_json(path, records)

    candidate = joblib.load(experiment.artifacts / "candidate.joblib")
    for task, model in (("sales", candidate["sales_model"]), ("lifecycle", candidate["lifecycle"])):
        model_path = experiment.artifacts / f"{task}-candidate.joblib"
        if not model_path.exists():
            joblib.dump({"model": model, "transform": candidate["transform"], "horizon": freeze["horizon"]}, model_path, compress=3)
    horizon_rows = valid_rows(pd.read_csv(output / "horizon_validation.csv"))
    horizons = experiment.config["sales"]["horizon_candidates"]
    log_run(
        _horizon_name(horizons, experiment.seed, 1), "horizon-analysis",
        {"model": "lgbm", "n_estimators": 60, "horizons": horizons,
         "runtime_seconds": decision["runtime_seconds"], "cohorts": decision["cohorts"],
         "split": "validation", "bootstrap_samples": experiment.config["sales"]["bootstrap_samples"]},
        horizon_rows, single=next(row for row in horizon_rows if row["selected"]),
    )
    sales_rows = valid_rows(pd.read_csv(output / "sales_validation.csv"))
    for row in sales_rows:
        model = row["model"]
        version = int(row["version"])
        log_run(
            f"sales-{model}-h{freeze['horizon']}-s42-v{version:02d}", "sales-forecasting",
            {"model": model, "parameters": json.loads(row["params"]), "split": "validation",
             "runtime_seconds": row["runtime_seconds"], "horizon": freeze["horizon"], "cohorts": sales["cohorts"]},
            sales_rows if row["selected"] else [row], single=row,
            candidate=bool(row["selected"]), task="sales" if row["best_in_family"] else None,
        )
    lifecycle_rows = valid_rows(pd.read_csv(output / "lifecycle_validation.csv"))
    for row in lifecycle_rows:
        model = row["model"]
        selected = model == freeze["lifecycle"]
        detail = lifecycle["model_details"].get(model) or {}
        version = detail.get("version", 1)
        log_run(
            f"life-{model}-s42-v{version:02d}", "product-lifecycle",
            {"model": model, "split": "validation", "confirmation_weeks": experiment.config["lifecycle"]["confirmation_weeks"],
             "cohorts": lifecycle["cohorts"], "model_details": detail},
            lifecycle_rows if selected else [row], single=row, candidate=selected, task="lifecycle",
        )
    similarity = read_json(output / "similarity_validation.json")
    log_run(
        "similar-resnet18-top5-v01", "product-similarity",
        {"split": "validation", "reference_split": "train", "metric": "cosine",
         "top_k": experiment.config["similarity"]["top_k"], "queries": similarity["queries"]},
        [similarity], single=similarity,
    )
    return records
