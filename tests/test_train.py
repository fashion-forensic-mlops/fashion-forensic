from pathlib import Path
from types import SimpleNamespace

import pytest

from coldstart import train


@pytest.fixture
def experiment(tmp_path):
    return SimpleNamespace(repo=tmp_path, archive=tmp_path / "reports/coldstart")


@pytest.mark.parametrize("path", [
    "reports/coldstart/child",
    "reports/coldstart_h12/child",
    "reports/coldstart_runs",
    "reports/coldstart_runs/../../other",
])
def test_training_only_targets_a_dedicated_run_directory(experiment, path):
    with pytest.raises(ValueError):
        train._run_directory(experiment, Path(path))


def test_fit_never_reuses_a_completed_directory(experiment, monkeypatch):
    relative = Path("reports/coldstart_runs/first")
    target = experiment.repo / relative
    target.mkdir(parents=True)
    marker = target / "manifest.json"
    marker.write_text("original", encoding="utf-8")

    def unexpected(*args, **kwargs):
        pytest.fail("An existing run must fail before opening data.")

    monkeypatch.setattr(train, "_prepare", unexpected)
    with pytest.raises(FileExistsError):
        train.fit_run(experiment, relative, ("sales",))
    assert marker.read_text(encoding="utf-8") == "original"


def test_replay_checks_every_hash_before_loading_models(experiment, monkeypatch):
    relative = Path("reports/coldstart_runs/first")
    target = experiment.repo / relative
    target.mkdir(parents=True)
    hashes = {}
    for template in train.FILES:
        name = template.format(task="sales")
        (target / name).write_text("original", encoding="utf-8")
        hashes[name] = train.sha256(target / name)
    train.write_json(target / "manifest.json", {
        "schema": 1, "status": "complete", "splits": list(train.SPLITS),
        "tasks": {"sales": {"winner": "mean"}}, "sha256": hashes,
    })
    (target / "sales_validation.csv").write_text("changed", encoding="utf-8")

    def unexpected(*args, **kwargs):
        pytest.fail("Replay deserialized an artifact before checking every hash.")

    monkeypatch.setattr(train.joblib, "load", unexpected)
    with pytest.raises(ValueError, match="sales_validation.csv"):
        train.replay_run(experiment, relative)


@pytest.mark.parametrize(("task", "expected"), [
    ("sales", ("sales",)), ("lifecycle", ("lifecycle",)), ("both", train.TASKS),
])
def test_cli_routes_each_requested_task(experiment, monkeypatch, task, expected):
    calls = []

    def record(run, output, tasks, *, maximum, runs_root):
        calls.append((run, output, tasks, maximum, runs_root))
        return {"status": "complete"}

    monkeypatch.setattr(train, "Experiment", lambda _: experiment)
    monkeypatch.setattr(train, "fit_run", record)
    output = Path("reports/coldstart_runs/first")
    assert train.main(["fit", "--run-dir", str(output), "--task", task]) == {"status": "complete"}
    assert calls == [(experiment, output, expected, None, None)]
