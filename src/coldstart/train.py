"""Train isolated H6/W4 candidates or verify previously saved results."""

import argparse
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    # Keep serialized project classes importable through the canonical package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from coldstart.data import (
    _checked_horizon_features,
    _horizon_panel,
    _horizon_versions,
    _id_digest,
)
from coldstart.experiment import (
    ROOT,
    Experiment,
    read_json,
    save_artifact,
    sha256,
    write_json,
)
from coldstart.lifecycle import fit_lifecycle
from coldstart.sales import fit_sales

SPLITS = ("train", "validation")
TASKS = ("sales", "lifecycle")
HORIZON = 6
CONFIRMATION_WEEKS = 4
FILES = ("{task}-validation.joblib", "{task}-candidate.joblib", "{task}_validation.csv")


def _git_state(root):
    command = ["git", "--no-optional-locks", "-C", str(root)]
    git_dir = root / ".git"
    if git_dir.is_dir():
        command = ["git", "--no-optional-locks", "--git-dir", str(git_dir), "--work-tree", str(root)]
    revision = subprocess.run(command + ["rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    status = subprocess.run(command + ["status", "--porcelain=v1", "--untracked-files=normal"],
                            capture_output=True, text=True, check=False)
    return {
        "head": revision.stdout.strip() if revision.returncode == 0 else None,
        "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
        "status": status.stdout.splitlines() if status.returncode == 0 else None,
        "error": (status.stderr.strip() or revision.stderr.strip()) or None,
    }


def _run_directory(experiment, path, runs_root=None):
    path = (experiment.repo / path).resolve()
    root = (experiment.repo / (runs_root or Path("reports/coldstart_runs"))).resolve()
    protected = [experiment.archive, (experiment.repo / "reports/coldstart_h12").resolve()]
    if any(root == p or root in p.parents or p in root.parents for p in protected):
        raise ValueError("Use a run directory separate from the H6 archive and the H12 study.")
    if path == root or not path.is_relative_to(root):
        raise ValueError("Use a child of reports/coldstart_runs or select a dedicated --runs-root.")
    return path


def _prepare(experiment, tasks):
    archive = experiment.archive
    audit_path = archive / "audit.json"
    audit = read_json(audit_path)
    print("CHECKING archived input versions and image preprocessing", flush=True)
    identity = _horizon_versions(experiment.repo, archive, audit)
    maximum = HORIZON
    if "lifecycle" in tasks:
        calendar = audit["data_audit"]["split_dates"]
        maximum = max(
            (pd.Timestamp(calendar[split]["label_cutoff_exclusive"])
             - pd.Timestamp(calendar[split]["earliest_first_sale"])).days // 7 + 2
            for split in SPLITS
        )
    print("LOADING chronological training and validation labels", flush=True)
    _, study = _horizon_panel(experiment.repo, maximum, audit)
    print("VERIFYING archived train-only feature transform", flush=True)
    features, pca = _checked_horizon_features(archive, study, audit)
    if (pca["pca_seed"], pca["pca_components"]) != (experiment.seed, experiment.config["pca_components"]):
        raise ValueError("The configuration differs from the archived train-only feature transform.")
    bundle = joblib.load(archive / "cache/features.joblib")
    prepared = {
        "articles": bundle["articles"].loc[features.index],
        "x": features,
        "transform": bundle["transform"],
    }
    return study, prepared, identity | {"train_only_pca": pca, "archive_audit_sha256": sha256(audit_path)}


def _split_input(task, block):
    x, y, metadata = block
    if task == "sales":
        return x, y, metadata.get("product_group_name"), metadata.index
    return x, y, metadata, y.index


def _sample(block, maximum, seed):
    x, y, categories, ids = block
    if maximum is None or len(x) <= maximum:
        return block
    rng = np.random.default_rng(seed)
    if isinstance(y, pd.DataFrame) and 0 < y["event"].sum() < len(y):
        events = np.flatnonzero(y["event"])
        censored = np.flatnonzero(~y["event"])
        low = max(1, maximum - len(censored))
        high = min(maximum - 1, len(events))
        count = min(high, max(low, round(maximum * len(events) / len(y))))
        positions = np.r_[rng.choice(events, count, replace=False),
                          rng.choice(censored, maximum - count, replace=False)]
    else:
        positions = rng.choice(len(x), size=maximum, replace=False)
    positions.sort()
    return (
        x[positions], y.iloc[positions] if isinstance(y, pd.DataFrame) else y[positions],
        None if categories is None else categories.iloc[positions], ids[positions],
    )


def _fit_task(experiment, task, study, prepared, maximum):
    if task == "sales":
        blocks, cohorts = experiment.sales_data(study, prepared, HORIZON, SPLITS)
    else:
        blocks, cohorts = experiment.lifecycle_data(study, prepared, SPLITS)
    sampled = {
        split: _sample(_split_input(task, blocks[split]), maximum, experiment.seed + i)
        for i, split in enumerate(SPLITS)
    }
    for split, (_, targets, _, ids) in sampled.items():
        cohorts[split] |= {
            "fitted_or_scored": len(ids), "article_ids_sha256": _id_digest(ids.astype(str)),
        }
        if task == "lifecycle":
            cohorts[split]["events_fitted_or_scored"] = int(targets["event"].sum())
    train_x, train_y, train_categories, train_ids = sampled["train"]
    val_x, val_y, val_categories, val_ids = sampled["validation"]
    if set(train_ids).intersection(val_ids):
        raise ValueError("Training and validation article IDs overlap.")
    print(f"TRAINING {task} seed={experiment.seed} n_train={len(train_y)} n_validation={len(val_y)}", flush=True)
    options = {"train_categories": train_categories, "val_categories": val_categories, "seed": experiment.seed}
    if task == "sales":
        winner, models, rows = fit_sales(train_x, train_y, val_x, val_y, n_jobs=experiment.jobs, **options)
        bundle = {"winner": winner, "models": models, "metrics": rows}
        chosen_model = models[winner]
    else:
        settings = {
            "rsf_feature_bins": experiment.config["lifecycle"].get("rsf_feature_bins"),
            "rsf": {"n_jobs": experiment.jobs}, "lgbm-hazard": {"n_jobs": experiment.jobs},
        }
        bundle = fit_lifecycle(train_x, train_y, val_x, val_y, settings=settings, **options)
        winner = bundle["winner"]
        rows = pd.DataFrame(bundle["metrics"])
        rows["selected"] = rows["model"].eq(winner)
        chosen_model = {"winner": winner, "weeks": bundle["weeks"], "models": {winner: bundle["models"][winner]}}
    bundle["cohorts"] = cohorts
    candidate = {"model": chosen_model, "transform": prepared["transform"], "horizon": HORIZON}
    return bundle, candidate, rows


def fit_run(experiment, path, tasks, maximum=None, *, runs_root=None):
    path = _run_directory(experiment, path, runs_root)
    if path.exists():
        raise FileExistsError(f"Run directory already exists: {path}. Choose a new path or use replay.")
    if not tasks or len(tasks) != len(set(tasks)) or set(tasks) - set(TASKS):
        raise ValueError("Choose sales, lifecycle, or both once each.")
    config = experiment.config
    if (experiment.validation_only or config["sales"]["selected_horizon"] != HORIZON
            or config["lifecycle"]["confirmation_weeks"] != CONFIRMATION_WEEKS):
        raise ValueError("Training requires the H6/W4 cold-start configuration.")
    if maximum is not None:
        if "sales" in tasks and maximum < 50:
            raise ValueError("The sampled sales fit requires at least 50 articles per split for KNN.")
        if maximum < 2:
            raise ValueError("The sampled lifecycle fit requires at least two articles per split.")
    study, prepared, identity = _prepare(experiment, tasks)
    code_names = ("train.py", "data.py", "experiment.py", "features.py", "sales.py", "lifecycle.py")
    code_root = Path(__file__).resolve().parent
    source = {
        "data_checkout": _git_state(experiment.repo),
        "code_checkout": _git_state(code_root.parents[1]) if code_root.parents[1] != experiment.repo else None,
        "code_sha256": {name: sha256(code_root / name) for name in code_names},
        "config_sha256": sha256(experiment.config_path),
        "settings": {
            "seed": experiment.seed, "model_jobs": experiment.jobs, "pca_components": config["pca_components"],
            "sales_horizon": HORIZON, "lifecycle": config["lifecycle"],
        },
        "inputs": identity,
        "packages": {name: version(name) for name in ("joblib", "lightgbm", "numpy", "pandas", "pyarrow",
                                                      "scikit-learn", "scikit-survival", "torch", "torchvision")},
    }
    path.mkdir(parents=True, exist_ok=False)
    summary, file_hashes = {}, {}
    for task in tasks:
        bundle, candidate, rows = _fit_task(experiment, task, study, prepared, maximum)
        validation_file, candidate_file, metrics_file = (path / name.format(task=task) for name in FILES)
        save_artifact(validation_file, bundle)
        save_artifact(candidate_file, candidate)
        rows.to_csv(metrics_file, index=False, mode="x")
        summary[task] = {"winner": bundle["winner"], "cohorts": bundle["cohorts"]}
        file_hashes.update({file.name: sha256(file) for file in (validation_file, candidate_file, metrics_file)})
        print(f"FITTED {task} candidate={bundle['winner']} metrics={metrics_file}", flush=True)
    manifest = {
        "schema": 1, "status": "complete", "scope": "validation", "splits": list(SPLITS),
        "max_articles_per_split": maximum, "sampled_run": maximum is not None,
        "source": source, "tasks": summary, "sha256": file_hashes,
    }
    write_json(path / "manifest.json", manifest)
    return manifest


def replay_run(experiment, path, *, runs_root=None):
    path = _run_directory(experiment, path, runs_root)
    manifest = read_json(path / "manifest.json")
    tasks = manifest["tasks"]
    if (manifest["schema"] != 1 or manifest["status"] != "complete" or manifest["splits"] != list(SPLITS)
            or not tasks or set(tasks) - set(TASKS)):
        raise ValueError("Invalid validation run manifest.")
    expected = {name.format(task=task) for task in tasks for name in FILES}
    if set(manifest["sha256"]) != expected:
        raise ValueError("The run manifest must account for each metrics and model file.")
    for name in expected:
        file = path / name
        if not file.is_file() or file.is_symlink() or sha256(file) != manifest["sha256"][name]:
            raise ValueError(f"Missing or changed run output: {name}")
    for task, summary in tasks.items():
        validation_file, candidate_file, metrics_file = (path / name.format(task=task) for name in FILES)
        bundle = joblib.load(validation_file)
        candidate = joblib.load(candidate_file)
        table = pd.read_csv(metrics_file)
        if (bundle["winner"] != summary["winner"] or candidate["horizon"] != HORIZON
                or table.loc[table.selected, "model"].tolist() != [bundle["winner"]]):
            raise ValueError(f"The {task} candidate and validation summary disagree.")
        saved_rows = pd.DataFrame(bundle["metrics"])
        pd.testing.assert_frame_equal(table[saved_rows.columns], saved_rows, check_dtype=False)
        print(f"LOADED {task} candidate={bundle['winner']} metrics={metrics_file}", flush=True)
    return manifest


def replay_archive(experiment):
    archive = experiment.archive
    frozen = read_json(archive / "frozen_selection.json")
    for task in TASKS:
        path = archive / f"artifacts/{task}-validation.joblib"
        if path.is_symlink() or sha256(path) != frozen["validation_artifact_sha256"][task]:
            raise ValueError(f"The archived {task} validation bundle failed SHA-256.")
        bundle = joblib.load(path)
        if bundle["winner"] != frozen[task]:
            raise ValueError(f"The archived {task} candidate disagrees with the frozen selection.")
        saved_rows = pd.DataFrame(bundle["metrics"])
        rows = pd.read_csv(archive / f"{task}_validation.csv")
        pd.testing.assert_frame_equal(rows[saved_rows.columns], saved_rows, check_dtype=False)
        print(f"LOADED archived {task} candidate={bundle['winner']}", flush=True)
    test_path = archive / "test_results.json"
    return {"frozen": frozen, "historical_test": read_json(test_path) if test_path.is_file() else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    fit = commands.add_parser("fit", help="Fit each requested validation candidate in a new directory.")
    fit.add_argument("--config", type=Path)
    fit.add_argument("--run-dir", type=Path, required=True)
    fit.add_argument("--runs-root", type=Path, help="Use a dedicated root for isolated training outputs.")
    fit.add_argument("--task", choices=("both", *TASKS), default="both")
    fit.add_argument("--max-articles-per-split", type=int, help="Explicitly run a small validation-only sample.")
    replay = commands.add_parser("replay", help="Verify saved files without fitting.")
    replay.add_argument("--config", type=Path)
    replay.add_argument("--run-dir", type=Path, help="Omit to verify the frozen H6/W4 archive.")
    replay.add_argument("--runs-root", type=Path, help="Use the same isolated root as the saved run.")
    args = parser.parse_args(argv)
    repo = Path(os.environ.get("FASHION_FORENSIC_REPO", ROOT)).expanduser().resolve()
    config = args.config.resolve() if args.config else repo / "configs/coldstart_train.yaml"
    experiment = Experiment(config)
    if args.mode == "fit":
        tasks = TASKS if args.task == "both" else (args.task,)
        result = fit_run(experiment, args.run_dir, tasks, maximum=args.max_articles_per_split, runs_root=args.runs_root)
        print(f"COMPLETE  {(_run_directory(experiment, args.run_dir, args.runs_root) / 'manifest.json')}")
    elif args.run_dir is not None:
        result = replay_run(experiment, args.run_dir, runs_root=args.runs_root)
    else:
        result = replay_archive(experiment)
        if result["historical_test"] is None:
            print("MISSING  archived test_results.json")
        else:
            print(f"LOADED historical held-out metrics {experiment.archive / 'test_results.json'}")
    return result


if __name__ == "__main__":
    main()
