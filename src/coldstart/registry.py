"""Audit the W&B evidence and check versioned candidate exports before any linking."""

import base64
import hashlib
import math
import tempfile
from pathlib import Path

import yaml

from .experiment import read_json, write_json
from .verification import TASKS, check_package, expected_files, reload_check

SOURCE_RUNS = {"sales": "sales-mlp-h6-s42-v02", "lifecycle": "life-neural-surv-s42-v01"}
GROUPS = {"life": "product-lifecycle", "sales": "sales-forecasting",
          "horizon": "horizon-analysis", "similar": "product-similarity"}


def _require_study(experiment):
    if not experiment.validation_only or experiment.output != experiment.repo / "reports/coldstart_h12":
        raise PermissionError("Use the separate H12 study to store registry evidence.")


def _match(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_match(v, right[k]) for k, v in left.items())
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_match(a, b) for a, b in zip(left, right, strict=True))
    if type(left) in (float, int) and type(right) in (float, int):
        return math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-8)
    return left == right


def audit_runs(experiment, api):
    """Compare the original local SDK summaries with a fresh server read. Never resume a run."""
    _require_study(experiment)
    config = experiment.config["wandb"]
    project = f"{config['entity']}/{config['project']}"
    original = read_json(experiment.archive / "wandb_runs.json")
    if len(original) != 15 or len({item["id"] for item in original.values()}) != 15:
        raise ValueError("Unexpected historical run inventory.")
    server = {r.id: r for r in api.runs(project, lazy=False)}
    checks = {}
    for name, item in original.items():
        run = server.get(item["id"])
        if run is None:
            checks[name] = {"id": item["id"], "verified": False, "state": "missing"}
            continue
        source = experiment.archive / item["local_directory"].replace("\\", "/") / "files"
        local = yaml.safe_load((source / "config.yaml").read_text(encoding="utf8"))
        summary = read_json(source / "wandb-summary.json")
        cfg = {k: entry["value"] for k, entry in local.items() if not k.startswith("_") and "value" in entry}
        metrics = {k: v for k, v in summary.items() if k.startswith(("val/", "test/")) and type(v) in (float, int)}
        mismatches = [k for k, v in cfg.items() if not _match(v, run.config.get(k))]
        missing_metrics = [k for k, v in metrics.items() if not _match(v, run.summary.get(k))]
        group = GROUPS[name.split("-")[0]]
        flags = {
            "name_url": run.name == name and run.url.rstrip("/") == item["url"].rstrip("/"),
            "group": run.group == group, "finished": run.state == "finished",
            "git": run.config.get("git_sha") == read_json(experiment.archive / "audit.json")["preparation"]["data"]["git_sha"],
            "dvc": bool(run.config.get("dvc_lock_sha256") and run.config.get("dvc_outputs")),
            "seed": run.config.get("seed") == 42,
            "config": bool(cfg) and not mismatches, "metrics": bool(metrics) and not missing_metrics,
        }
        checks[name] = {
            "id": run.id, "url": item["url"], "state": run.state, "verified": all(flags.values()),
            "checks": flags, "config_keys": len(cfg), "numeric_metrics": len(metrics),
            "config_mismatches": mismatches, "metric_mismatches": missing_metrics,
        }
    write_json(experiment.output / "original_runs_audit.json", checks)
    return checks


def _verify_manifest(artifact, expected):
    source_digest = artifact.digest
    entries = artifact.manifest.entries
    if set(entries) != set(expected) or artifact.type != "model":
        raise ValueError("Unexpected source manifest or artifact type.")
    for name, local in expected.items():
        entry = entries[name]
        with local.open("rb") as stream:
            digest = base64.b64encode(hashlib.file_digest(stream, "md5").digest()).decode()
        if entry.ref is not None or entry.digest != digest or entry.size != local.stat().st_size:
            raise ValueError(f"Manifest differs from the trusted export: {name}")
    if source_digest != artifact.manifest.digest():
        raise ValueError("Artifact digest and manifest disagree.")


def get_sources(experiment, api, audit):
    _require_study(experiment)
    config = experiment.config["wandb"]
    target = f"{config['entity']}/{config['project']}"
    records = {}
    for task in TASKS:
        owner = audit[SOURCE_RUNS[task]]
        if not owner["verified"]:
            raise ValueError(f"Missing verified {task} source run.")
        name = f"{target}/fashion-forensic-coldstart-{task}"
        artifacts = [art for art in api.artifacts("model", name) if getattr(art.logged_by(), "id", None) == owner["id"]]
        if len(artifacts) != 1:
            raise ValueError("Expected one unambiguous export from the frozen source run.")
        source = f"{name}:{artifacts[0].version}"
        artifact = api.artifact(source, type="model")
        source_digest = artifact.digest
        if artifact.digest != artifacts[0].digest or artifact.source_qualified_name != source:
            raise ValueError("The explicit source version changed.")
        _verify_manifest(artifact, expected_files(experiment, task))
        records[task] = {
            "source": source, "source_run_id": owner["id"], "digest": source_digest,
            "aliases": sorted(artifact.aliases), "url": artifact.url, "collection": f"fashion-forensic-{task}",
        }
    write_json(experiment.output / "source_versions.json", records)
    return records


def verify_downloads(experiment, api, records, *, registered=False, save_report=True):
    """Download explicit verified versions without SDK cache reuse. No local fallback."""
    _require_study(experiment)
    label = "registry" if registered else "source"
    with tempfile.TemporaryDirectory(prefix="coldstart-") as tmp:
        root = Path(tmp)
        for task in TASKS:
            record = records[task]
            path = record["registry_version"] if registered else record["source"]
            artifact = api.artifact(path, type="model")
            if registered and (not artifact.is_link or artifact.qualified_name != path
                               or "candidate" not in artifact.aliases
                               or path.split("/")[-1].split(":")[0] != record["collection"]):
                raise ValueError("Expected an explicit Registry candidate link in the verified collection.")
            if artifact.digest != record["digest"] or artifact.source_qualified_name != record["source"]:
                raise ValueError(f"Different {task} source version.")
            _verify_manifest(artifact, expected_files(experiment, task))
            folder = root / task
            folder.mkdir()
            artifact.download(root=str(folder), skip_cache=True)
            artifact.verify(root=str(folder))
            check_package(experiment, task, folder)
        result = reload_check(root)
    result["origin"] = label
    result["versions"] = {k: v["registry_version" if registered else "source"] for k, v in records.items()}
    result["artifact_digests"] = {k: v["digest"] for k, v in records.items()}
    if save_report:
        write_json(experiment.output / f"{label}_reload.json", result)
    return result
