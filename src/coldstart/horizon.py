"""A validation-only study. H6 selections and artifacts are immutable inputs."""

import hashlib
import json
import subprocess
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .data import load_horizon_inputs
from .experiment import read_json, sha256, write_json
from .sales import HORIZON_ROUNDS, _lightgbm_params, run_horizon

FILES = ("horizon_validation.csv", "weekly_history.csv", "weekly_fits.csv", "cache/validation_predictions.npz")


def _key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _plan(experiment, inputs):
    c = experiment.config
    if inputs.identity["pca_components"] != c["pca_components"] or inputs.identity["pca_seed"] != experiment.seed:
        raise ValueError("The archived train-only transform and the requested configuration disagree.")
    return {
        "schema": 2, "sales": c["sales"], "seed": experiment.seed,
        "model": "lgbm", "version": "v02", "splits": ["train", "validation"],
        "baseline": "train mean per article age", "evaluation": "validation total WAPE (%)",
        "selection": "longest beating its baseline within tolerance of the minimum; else exploratory minimum",
        "resampling": "paired product_code with replacement; all tied minima credited",
        "params": _lightgbm_params(HORIZON_ROUNDS, experiment.seed, experiment.jobs),
        "inputs": inputs.identity,
        "source": {name: sha256(Path(__file__).with_name(name)) for name in ("sales.py", "horizon.py")},
        "packages": {name: version(name) for name in ("lightgbm", "numpy", "pandas", "scikit-learn")},
    }


def _check_cache(root, plan):
    frozen = read_json(root / "experiment_plan.json")
    if frozen != plan:
        proof = root / "replay_check.json"
        replay = read_json(proof) if proof.exists() else {}
        if (replay.get("fit_key") != _key(frozen) or replay.get("replay_key") != _key(plan)
                or _without_source(frozen) != _without_source(plan)):
            raise ValueError("Study settings, data or features changed. Refusing stale horizon cache.")
    decision = read_json(root / "horizon_decision.json")
    if decision["provenance"]["cache_key"] != _key(frozen):
        raise ValueError("Incompatible study fingerprint.")
    for filename in FILES:
        if sha256(root / filename) != decision["files_sha256"].get(filename):
            raise ValueError(f"Changed study output: {filename}")
    comparison = pd.read_csv(root / "horizon_validation.csv")
    selected = comparison.loc[comparison.selected, "horizon"].tolist()
    minimum = comparison.loc[comparison.is_minimum, "horizon"].tolist()
    if (selected != [decision["selected_horizon"]] or minimum != decision["minimum_horizons"]
            or not minimum or minimum[0] != decision["minimum_horizon"]
            or comparison.horizon.tolist() != plan["sales"]["horizon_candidates"]):
        raise ValueError("Decision and validation table disagree.")
    return comparison, decision


def _without_source(plan):
    inputs = {k: v for k, v in plan["inputs"].items() if k not in {"data_code_sha256", "feature_code_sha256"}}
    return {k: v for k, v in plan.items() if k != "source"} | {"inputs": inputs}


def verify_replay(experiment):
    """After code-only maintenance, verify every statistic from frozen raw predictions without refitting."""
    if not experiment.validation_only or experiment.output != experiment.repo / "reports/coldstart_h12":
        raise PermissionError("Replay requires the separate validation study.")
    root = experiment.output
    frozen = read_json(root / "experiment_plan.json")
    cfg = experiment.config["sales"]
    inputs = load_horizon_inputs(experiment.repo, experiment.archive, max(cfg["horizon_candidates"]))
    current = _plan(experiment, inputs)
    if _without_source(frozen) != _without_source(current):
        raise ValueError("Configuration, feature identity or data changed. Replay is unsafe.")
    expected, decision = _check_cache(root, frozen)
    with np.load(experiment.cache / "validation_predictions.npz", allow_pickle=False) as cache:
        if str(cache["cache_key"]) != _key(frozen) or not np.array_equal(cache["article_ids"], inputs.val_ids):
            raise ValueError("Validation predictions have the wrong provenance or row order.")
        np.testing.assert_array_equal(cache["train_mean"], inputs.train_y.mean(axis=0))
        choice, replay = run_horizon(
            inputs.train_x, inputs.train_y, inputs.val_x, inputs.val_y, inputs.val_groups,
            candidates=cfg["horizon_candidates"], seed=experiment.seed, bootstrap_samples=cfg["bootstrap_samples"],
            tolerance=cfg["wape_tolerance_pp"], n_jobs=experiment.jobs, predictions=cache["raw"],
            weekly_history=pd.read_csv(root / "weekly_history.csv"),
        )
    if choice != decision["selected_horizon"] or replay.attrs["bootstrap_summary"] != decision["bootstrap"]:
        raise ValueError("The selection or bootstrap results changed.")
    replay.attrs.clear()
    replay["n_train"], replay["n_validation"] = len(inputs.train_y), len(inputs.val_y)
    replay["decision"] = replay["decision"].replace("", np.nan)
    pd.testing.assert_frame_equal(replay, expected, check_dtype=False, atol=1e-10, rtol=1e-12)
    write_json(root / "replay_check.json", {
        "fit_key": _key(frozen), "replay_key": _key(current), "verified_horizons": len(expected),
        "paired_draws": decision["bootstrap"]["valid_draws"], "training": False,
    })
    return _check_cache(root, current)


def study_horizons(experiment, candidates, *, allow_fit=False):
    start = perf_counter()
    root = experiment.output
    settings = experiment.config["sales"]
    plan_path = root / "experiment_plan.json"
    decision_path = root / "horizon_decision.json"
    if settings.get("selected_horizon") is not None or settings.get("required_horizon") is not None:
        raise ValueError("The validation-only study must leave the horizon unlocked.")
    if not decision_path.is_file() and not allow_fit:
        raise FileNotFoundError("MISSING horizon decision. Only an explicit first fit may create it.")
    print(f"LightGBM v02 seed={experiment.seed} candidates={candidates} source=train + validation "
          f"params={_lightgbm_params(HORIZON_ROUNDS, experiment.seed, experiment.jobs)}", flush=True)
    inputs = load_horizon_inputs(experiment.repo, experiment.archive, max(candidates))
    plan = _plan(experiment, inputs)
    print(f"n_train={len(inputs.train_y)} n_validation={len(inputs.val_y)} "
          f"features=LOADED {inputs.identity['features_sha256'][:12]}", flush=True)
    if decision_path.exists():
        rows, decision = _check_cache(root, plan)
        print(f"LOADED LightGBM v02 verified cache in {perf_counter()-start:.3f}s", flush=True)
        return rows, decision
    if candidates != tuple(range(1, 13)):
        raise PermissionError("Only the separate 1–12 study is authorized for a first fit.")
    revision = subprocess.check_output(
        ["git", "--no-optional-locks", "rev-parse", "HEAD"], cwd=experiment.repo, text=True
    ).strip()
    root.mkdir(parents=True, exist_ok=True)
    experiment.cache.mkdir(exist_ok=True)
    if any((root / file).exists() for file in FILES) or plan_path.exists():
        raise FileExistsError("Incomplete study found. Review it before any new fit.")
    with plan_path.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2, allow_nan=False)
        stream.write("\n")
    horizon, rows = run_horizon(
        inputs.train_x, inputs.train_y, inputs.val_x, inputs.val_y, inputs.val_groups,
        candidates=candidates, seed=experiment.seed, bootstrap_samples=settings["bootstrap_samples"],
        tolerance=settings["wape_tolerance_pp"], n_jobs=experiment.jobs,
    )
    if horizon is None:
        raise ValueError("Zero validation volume. No WAPE decision can be made.")
    attrs = rows.attrs.copy()
    rows.attrs.clear()
    np.savez_compressed(
        experiment.cache / "validation_predictions.npz", raw=attrs["predictions"],
        article_ids=inputs.val_ids, train_mean=inputs.train_y.mean(axis=0), cache_key=_key(plan),
    )
    attrs["weekly_history"].to_csv(root / "weekly_history.csv", index=False)
    fits = pd.DataFrame(attrs["weekly_fits"])
    fits["params"] = fits.params.map(lambda p: json.dumps(p, sort_keys=True))
    fits.to_csv(root / "weekly_fits.csv", index=False)
    rows["n_train"], rows["n_validation"] = len(inputs.train_y), len(inputs.val_y)
    rows.to_csv(root / "horizon_validation.csv", index=False)
    minima = rows.loc[rows.is_minimum, "horizon"].tolist()
    indexed = rows.set_index("horizon")
    decision = {
        "selected_horizon": int(horizon), "minimum_horizon": minima[0], "minimum_horizons": minima,
        "reason": attrs["decision"], "scope": "validation recommendation only",
        "selected_minus_h6_pp": float(indexed.at[horizon, "wape_total_pct"] - indexed.at[6, "wape_total_pct"]),
        "cohorts": inputs.audit, "runtime_seconds": attrs["runtime_seconds"],
        "bootstrap": attrs["bootstrap_summary"], "fit_status": attrs["fit_status"],
        "fit_seconds": float(fits.fit_seconds.sum()), "estimator_count": len(fits),
        "provenance": {
            "git_sha": revision, "dvc_lock_sha256": inputs.identity["dvc_lock_sha256"],
            "feature_sha256": inputs.identity["features_sha256"], "cache_key": _key(plan),
            "seed": experiment.seed,
        },
        "files_sha256": {file: sha256(root / file) for file in FILES},
    }
    write_json(decision_path, decision)
    return _check_cache(root, plan)
