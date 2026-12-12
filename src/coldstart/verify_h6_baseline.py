"""Reproduce the frozen H6 candidate's archived validation WAPE."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .batch_sales import CANDIDATE_SHA256, HORIZON, load_frozen_sales
from .data import load_horizon_inputs
from .experiment import ROOT, read_json
from .sales import predict_sales

VALIDATION_ARTICLES = 8514
VALIDATION_ZERO_WEEKS = 9301


def verify_baseline(repo):
    """Predict the original validation cohort and check the archived score."""
    repo = Path(repo).expanduser().resolve()
    archive = repo / "reports/coldstart"
    frozen = read_json(archive / "frozen_selection.json")
    decision = read_json(archive / "horizon_decision.json")
    if (frozen["horizon"], frozen["sales"], decision["selected_horizon"]) != (HORIZON, "mlp", HORIZON):
        raise ValueError("The frozen selection and archived horizon decision must agree on H6 MLP.")
    if decision["cohorts"]["validation"]["used"] != VALIDATION_ARTICLES:
        raise ValueError("The archived validation cohort count has changed.")
    rows = pd.read_csv(archive / "sales_validation.csv")
    selected = rows.loc[rows["selected"]]
    if len(selected) != 1:
        raise ValueError("The archived validation table must select one H6 MLP v02 row.")
    score = selected.iloc[0]
    if (score["model"], score["version"], score["horizon"]) != ("mlp", 2, HORIZON):
        raise ValueError("The archived validation row must describe H6 MLP v02.")
    archived_wape = float(score["wape_total_pct"]) / 100
    candidate = load_frozen_sales(archive)

    with threadpool_limits(limits=2):
        inputs = load_horizon_inputs(repo, archive, HORIZON)
        predictions = predict_sales(candidate["model"], inputs.val_x)
    actual = inputs.val_y
    if (inputs.audit["label_splits"] != ["train", "validation"] or len(inputs.val_ids) != VALIDATION_ARTICLES
            or actual.shape != (VALIDATION_ARTICLES, HORIZON) or predictions.shape != actual.shape):
        raise ValueError("The replay cohort or prediction shape differs from the archived H6 validation.")
    zeros = int(np.count_nonzero(actual == 0))
    if zeros != VALIDATION_ZERO_WEEKS:
        raise ValueError("The H6 targets must retain the original zero-sales weeks.")

    actual_totals = actual.sum(axis=1)
    predicted_totals = predictions.sum(axis=1)
    actual_units = float(actual_totals.sum())
    absolute_error_units = float(np.abs(predicted_totals - actual_totals).sum())
    if not np.isfinite(absolute_error_units) or actual_units <= 0:
        raise ValueError("The validation WAPE requires finite errors and positive observed volume.")
    wape = absolute_error_units / actual_units
    if not np.isclose(wape, archived_wape, rtol=0, atol=1e-6) or not np.isclose(wape, 0.89322, rtol=0, atol=5e-6):
        raise ValueError(f"Computed H6 validation WAPE {wape:.9f} disagrees with archive {archived_wape:.9f}.")

    return {
        "split": "validation",
        "model": "H6 MLP v02",
        "rows": len(inputs.val_ids),
        "weeks": HORIZON,
        "zero_sales_weeks": zeros,
        "actual_total_units": int(actual_units),
        "absolute_error_total_units": absolute_error_units,
        "wape_total": wape,
        "wape_total_pct": wape * 100,
        "archived_wape_total": archived_wape,
        "validation_ids_sha256": inputs.identity["validation_ids_sha256"],
        "dvc_lock_sha256": inputs.identity["dvc_lock_sha256"],
        "candidate_sha256": CANDIDATE_SHA256,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(os.environ.get("FASHION_FORENSIC_REPO", ROOT)))
    args = parser.parse_args(argv)
    print(json.dumps(verify_baseline(args.repo), indent=2))


if __name__ == "__main__":
    main()
