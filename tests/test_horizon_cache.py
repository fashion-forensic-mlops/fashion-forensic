"""Archive and cache boundaries using isolated files and validation-only fixtures."""

import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from coldstart import experiment, horizon
from coldstart.experiment import Experiment, read_json, sha256, write_json


@pytest.fixture
def make_experiment(tmp_path, monkeypatch):
    monkeypatch.setenv("FASHION_FORENSIC_REPO", str(tmp_path))
    monkeypatch.delenv("FASHION_FORENSIC_RAW", raising=False)

    def create(output="reports/coldstart_h12", *, validation_only=True):
        config = {
            "output": output,
            "validation_only": validation_only,
            "seed": 42,
            "model_jobs": 2,
            "pca_components": 32,
            "sales": {
                "horizon_candidates": list(range(1, 13)) if validation_only else [2, 4, 6],
                "bootstrap_samples": 500,
                "wape_tolerance_pp": 2,
                "required_horizon": None,
                "selected_horizon": None if validation_only else 6,
            },
        }
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        return Experiment(path)

    return create


def _unexpected_execution(*args, **kwargs):
    pytest.fail("The archive reader must never run a model fit or retrieve missing targets.")


@pytest.fixture
def cached_study(make_experiment, monkeypatch):
    run = make_experiment()
    run.cache.mkdir(parents=True)
    inputs = SimpleNamespace(
        train_y=np.full((3, 12), 2.0),
        val_y=np.ones((2, 12)),
        identity={
            "pca_seed": 42, "pca_components": 32,
            "dvc_lock_sha256": "a" * 64, "features_sha256": "b" * 64,
            "validation_ids_sha256": "c" * 64,
        },
    )
    monkeypatch.setattr(horizon, "load_horizon_inputs", lambda *args: inputs)
    monkeypatch.setattr(horizon, "run_horizon", _unexpected_execution)
    plan = horizon._plan(run, inputs)
    write_json(run.output / "experiment_plan.json", plan)
    weeks = np.arange(1, 13)
    comparison = pd.DataFrame({
        "horizon": weeks,
        "wape_total_pct": 100 / weeks,
        "baseline_wape_total_pct": 100.0,
        "is_minimum": weeks == 12,
        "selected": weeks == 12,
        "n_train": 3,
        "n_validation": 2,
    })
    comparison.to_csv(run.output / "horizon_validation.csv", index=False)
    history = pd.DataFrame({
        "week": np.repeat(weeks, 60), "round": np.tile(np.arange(1, 61), 12),
        "train_mae": 0.0, "validation_mae": 1.0,
    })
    history.to_csv(run.output / "weekly_history.csv", index=False)
    pd.DataFrame({"week": weeks, "fit_seconds": 0.0, "predict_seconds": 0.0}).to_csv(
        run.output / "weekly_fits.csv", index=False,
    )
    forecasts = inputs.val_y.copy()
    forecasts[:, 0] = 2.0
    np.savez_compressed(
        run.cache / "validation_predictions.npz", raw=forecasts,
        article_ids=["0000000001", "0000000002"], train_mean=inputs.train_y.mean(axis=0),
        cache_key=horizon._key(plan),
    )
    decision = {
        "selected_horizon": 12, "minimum_horizon": 12, "minimum_horizons": [12],
        "provenance": {
            "cache_key": horizon._key(plan),
            "dvc_lock_sha256": inputs.identity["dvc_lock_sha256"],
            "feature_sha256": inputs.identity["features_sha256"],
            "seed": 42,
        },
        "files_sha256": {name: sha256(run.output / name) for name in horizon.FILES},
    }
    write_json(run.output / "horizon_decision.json", decision)
    return run, plan


@pytest.mark.parametrize("allow_fit", [False, True])
def test_valid_cache_reloads_without_fitting(cached_study, allow_fit):
    run, _ = cached_study
    rows, decision = run.run_horizon(allow_fit=allow_fit)
    assert rows.horizon.tolist() == list(range(1, 13))
    assert decision["selected_horizon"] == 12
    assert not run.archive.exists()


@pytest.mark.parametrize("section,field,new_value", [
    ("sales", "wape_tolerance_pp", 3),
    ("sales", "bootstrap_samples", 1000),
    ("inputs", "dvc_lock_sha256", "d" * 64),
    ("inputs", "features_sha256", "e" * 64),
    ("inputs", "validation_ids_sha256", "f" * 64),
    ("source", "sales.py", "0" * 64),
])
def test_cache_rejects_changed_inputs(cached_study, section, field, new_value):
    run, original = cached_study
    changed = deepcopy(original)
    changed[section][field] = new_value
    with pytest.raises(ValueError):
        horizon._check_cache(run.output, changed)


@pytest.mark.parametrize("filename", horizon.FILES)
def test_every_cached_output_is_hashed(cached_study, filename):
    run, plan = cached_study
    path = run.output / filename
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError):
        horizon._check_cache(run.output, plan)


@pytest.mark.parametrize("field", ["selected_horizon", "minimum_horizons", "cache_key"])
def test_cache_rejects_decision_tampering(cached_study, field):
    run, plan = cached_study
    path = run.output / "horizon_decision.json"
    decision = read_json(path)
    if field == "cache_key":
        decision["provenance"]["cache_key"] = "bad fingerprint"
    else:
        decision[field] = [1] if field == "minimum_horizons" else 1
    write_json(path, decision)
    with pytest.raises(ValueError):
        horizon._check_cache(run.output, plan)


def test_missing_study_requires_explicit_first_fit(make_experiment, monkeypatch):
    run = make_experiment()
    monkeypatch.setattr(horizon, "load_horizon_inputs", _unexpected_execution)
    monkeypatch.setattr(horizon, "run_horizon", _unexpected_execution)
    with pytest.raises(FileNotFoundError):
        run.run_horizon()
    assert not run.output.exists()


@pytest.mark.parametrize("output", ["reports", "reports/coldstart/child", "reports/../outside"])
def test_validation_output_must_be_disjoint_from_archive(make_experiment, monkeypatch, output):
    run = make_experiment(output)
    monkeypatch.setattr(horizon, "study_horizons", _unexpected_execution)
    with pytest.raises(ValueError):
        run.run_horizon(allow_fit=True)


def test_archived_horizon_read_is_immutable(make_experiment):
    run = make_experiment("reports/coldstart", validation_only=False)
    run.archive.mkdir(parents=True)
    pd.DataFrame({"horizon": [2, 4, 6]}).to_csv(run.archive / "horizon_validation.csv", index=False)
    write_json(run.archive / "horizon_decision.json", {"selected_horizon": 6})
    before = {p.name: sha256(p) for p in run.archive.iterdir()}
    comparison, decision = run.run_horizon()
    assert comparison.horizon.tolist() == [2, 4, 6] and decision["selected_horizon"] == 6
    with pytest.raises(PermissionError):
        run.run_horizon(allow_fit=True)
    for operation in (run.run_sales, run.run_lifecycle, run.consolidate):
        with pytest.raises(PermissionError):
            operation()
    assert {p.name: sha256(p) for p in run.archive.iterdir()} == before


def test_validation_only_study_disallows_legacy_stages(make_experiment, monkeypatch):
    run = make_experiment()
    monkeypatch.setattr(experiment, "read_json", _unexpected_execution)
    for operation in (run.evaluate_test, run.run_sales, run.run_lifecycle):
        with pytest.raises(PermissionError):
            operation()
    assert not run.archive.exists() and not run.output.exists()


def test_missing_historical_test_never_triggers_scoring(make_experiment, monkeypatch):
    run = make_experiment("reports/coldstart", validation_only=False)
    monkeypatch.setattr(run, "study", _unexpected_execution)
    monkeypatch.setattr(experiment.joblib, "load", _unexpected_execution)
    with pytest.raises(FileNotFoundError):
        run.evaluate_test()
    assert not run.archive.exists()
    run.archive.mkdir(parents=True)
    write_json(run.archive / "test_results.json", {"archived": True})
    assert run.evaluate_test() == {"archived": True}


@pytest.mark.parametrize("stage", ["test", "all", "sales", "lifecycle"])
def test_cli_refuses_legacy_training_and_test(monkeypatch, stage):
    monkeypatch.setattr(sys, "argv", ["coldstart", stage])
    monkeypatch.setattr(experiment, "Experiment", _unexpected_execution)
    with pytest.raises(SystemExit) as failure:
        experiment.main()
    assert failure.value.code == 2
