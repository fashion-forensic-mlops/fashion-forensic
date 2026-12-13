"""Reload trusted, versioned candidates in a fresh interpreter, without a model fallback."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from .experiment import Experiment, read_json, sha256, write_json

TASKS = ("sales", "lifecycle")
RTOL = 1e-5
ATOL = 1e-6


def expected_files(experiment, task):
    """The validation bundles are deliberately excluded from the candidate packages."""
    if task not in TASKS:
        raise ValueError("Unknown candidate task.")
    name = f"{task}-candidate.joblib"
    return {
        name: experiment.archive / "artifacts" / name,
        "coldstart.yaml": experiment.repo / "configs/coldstart.yaml",
        "input_output_schema.json": experiment.archive / "artifacts/input_output_schema.json",
    }


def check_package(experiment, task, folder):
    expected = expected_files(experiment, task)
    actual = {p.name for p in folder.iterdir()}
    if actual != set(expected) or any(p.is_symlink() or not p.is_file() for p in folder.iterdir()):
        raise ValueError("Expected exactly three regular candidate files.")
    hashes = {name: sha256(folder / name) for name in expected}
    if hashes != {name: sha256(path) for name, path in expected.items()}:
        raise ValueError("Candidate package differs from the trusted local export.")
    config = yaml.safe_load((folder / "coldstart.yaml").read_text(encoding="utf8"))
    schema = read_json(folder / "input_output_schema.json")
    frozen = read_json(experiment.archive / "frozen_selection.json")
    if (schema["forecast_horizon"] != 6 or frozen["horizon"] != 6 or frozen["sales"] != "mlp"
            or frozen["lifecycle"] != "neural-surv" or config["sales"]["selected_horizon"] != 6
            or config["lifecycle"]["confirmation_weeks"] != 4 or config["seed"] != 42
            or schema["input"] != {"image": "local path or PIL image", "first_sale_date": "YYYY-MM-DD"}
            or schema["outputs"] != ["sales", "lifecycle", "similarity"]
            or schema["feature_names"] != [f"image_pca_{i}" for i in range(1, 33)] + [
                "iso_week_sin", "iso_week_cos", "weekday_sin", "weekday_cos"]
            or schema["image_features"] != read_json(experiment.archive / "audit.json")["image_audit"]["encoder"]):
        raise ValueError("Unexpected candidate schema, encoder or frozen selection.")
    return hashes


def validate_prediction(result, article_id, date):
    from .demo_report import _check_matches

    sales, life = result["sales"], result["lifecycle"]
    units = np.asarray(sales["weekly_units"])
    if sales["model"] != "mlp" or units.shape != (6,) or not np.isfinite(units).all() or (units < 0).any():
        raise ValueError("Invalid H6 forecast.")
    np.testing.assert_allclose(units.sum(), sales["total_units"], rtol=RTOL, atol=ATOL)
    weeks = np.asarray(life["weeks"])
    curve = np.asarray(life["survival_probability"])
    if (life["model"] != "neural-surv" or not np.array_equal(weeks, np.arange(1, 52))
            or curve.shape != weeks.shape or not np.isfinite(curve).all()
            or np.any((curve < 0) | (curve > 1)) or np.any(np.diff(curve) > 1e-7)):
        raise ValueError("Invalid W4 survival curve.")
    crossing = weeks[curve <= .5]
    if (life["median_weeks"], life["beyond_week"]) != (
        (int(crossing[0]), None) if len(crossing) else (None, int(weeks[-1]))
    ):
        raise ValueError("Inconsistent survival median.")
    _check_matches(result["similarity"], article_id, date)
    if len(result["similarity"]["matches"]) != 5:
        raise ValueError("Expected five references for the fixed validation image.")


def _predict(experiment, root, *, downloaded):
    from .demo_report import validation_query
    from .similarity import ProductPredictor

    if downloaded:
        for task in TASKS:
            check_package(experiment, task, root / task)
        payloads = {task: joblib.load(root / task / f"{task}-candidate.joblib") for task in TASKS}
        mlp = payloads["sales"]["model"].steps[-1][1]
        survival = payloads["lifecycle"]["model"]
        if (type(mlp).__name__ != "MLPRegressor" or tuple(mlp.hidden_layer_sizes) != (128, 64)
                or mlp.n_outputs_ != 6 or survival["winner"] != "neural-surv"
                or set(survival["models"]) != {"neural-surv"}
                or any(p["horizon"] != 6 or p["transform"].pca.n_components_ != 32 for p in payloads.values())):
            raise ValueError("The payloads do not match the two selected models.")
        model = ProductPredictor.from_candidates(
            payloads["sales"], payloads["lifecycle"], experiment.archive, experiment.repo,
        )
    else:
        model = ProductPredictor(experiment.archive, experiment.repo)
    article_id, image, date = validation_query(experiment)
    result = model.predict_product(image, date)
    validate_prediction(result, article_id, date)
    matches = result["similarity"]["matches"]
    return {
        "device": str(model.encoder.device), "date": date, "id": article_id,
        "forecast": result["sales"]["weekly_units"], "total": result["sales"]["total_units"],
        "survival": result["lifecycle"]["survival_probability"], "median": result["lifecycle"]["median_weeks"],
        "beyond": result["lifecycle"]["beyond_week"], "score": result["similarity"]["visual_redundancy_score"],
        "reference_ids": [row["article_id"] for row in matches],
        "similarities": [row["cosine_similarity"] for row in matches],
    }


def reload_check(root):
    experiment = Experiment()
    verified = {task: check_package(experiment, task, root / task) for task in TASKS}
    for task in TASKS:
        path = experiment.archive / f"artifacts/{task}-validation.joblib"
        if sha256(path) != read_json(experiment.archive / "frozen_selection.json")["validation_artifact_sha256"][task]:
            raise ValueError("The corresponding validation bundle has changed.")
    selection = pd.read_csv(experiment.archive / "sales_validation.csv")
    if selection.loc[selection.selected, ["model", "version"]].values.tolist() != [["mlp", 2]]:
        raise ValueError("The validation version is not MLP v02.")
    before = _predict(experiment, root, downloaded=False)
    with tempfile.TemporaryDirectory() as scratch:
        result = Path(scratch) / "prediction.json"
        subprocess.run(
            [sys.executable, "-B", "-m", "coldstart.verification", str(root.resolve()), str(result)],
            check=True, timeout=600,
        )
        after = read_json(result)
    for key in ("device", "date", "id", "median", "beyond", "reference_ids"):
        if before[key] != after[key]:
            raise ValueError(f"Reload mismatch for {key}.")
    differences = {}
    for key in ("forecast", "total", "survival", "similarities", "score"):
        np.testing.assert_allclose(before[key], after[key], rtol=RTOL, atol=ATOL)
        differences[key] = float(np.max(np.abs(np.subtract(before[key], after[key]))))
    return {
        "passed": True, "split": "validation", "fresh_process": True, "rtol": RTOL, "atol": ATOL,
        "device": before["device"], "max_absolute_differences": differences, "file_sha256": verified,
        "weekly_values": len(before["forecast"]), "total_units": before["total"],
        "median_week": before["median"], "grid_weeks": len(before["survival"]),
        "matches": len(before["reference_ids"]), "redundancy": before["score"],
        "local_dependencies": ["ResNet18 IMAGENET1K_V1", "train visual catalog", "validation query"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    if args.result.exists():
        raise FileExistsError("Use a fresh temporary result.")
    write_json(args.result, _predict(Experiment(), args.root, downloaded=True))
