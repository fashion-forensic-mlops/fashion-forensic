"""Explicit W&B publishing for aggregate charts. No notebook imports this entry point."""

import argparse
from pathlib import Path

import pandas as pd

from .experiment import Experiment, read_json, sha256
from .registry import audit_runs
from .tracking import track_horizon, track_reports


def publish(experiment):
    import wandb

    output = experiment.output
    if not experiment.validation_only or output == experiment.archive:
        raise PermissionError("Use the separate validation-only study.")
    audit = audit_runs(experiment, wandb.Api(timeout=30))
    if not all(item["verified"] for item in audit.values()):
        raise ValueError("Unverified source run. Historical logging stopped.")
    decision = read_json(output / "horizon_decision.json")
    for name, expected in decision["files_sha256"].items():
        if sha256(output / name) != expected:
            raise ValueError("The horizon comparison has changed.")

    def charts(*names):
        return {name: output / "figures" / f"{name}.png" for name in names}

    track_horizon(experiment, figures=charts("horizon_comparison", "horizon_training"))
    for task, group, images in (
        ("sales", "sales-forecasting", charts("sales_knn", "sales_mlp", "sales_validation")),
        ("life", "product-lifecycle", charts("lifecycle_c_index", "lifecycle_survival")),
    ):
        sources = {key: row["id"] for key, row in audit.items() if key.startswith(f"{task}-")}
        series = pd.read_csv(output / "cache" / f"{task}_series.csv")
        if task == "sales":
            # One leaderboard point for every historical configuration, including the two baselines.
            board = pd.read_csv(output / "sales_leaderboard.csv")
            metrics = board.melt(
                id_vars=["model", "version"], value_vars=["wape_total_pct", "mae_total", "bias_total"],
                var_name="metric", value_name="value",
            )
            series = pd.concat([series, metrics.assign(step=6)], ignore_index=True)
        track_reports(experiment, group, images, sources, series=series)
    return read_json(output / "wandb_runs.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/coldstart_h12.yaml"))
    args = parser.parse_args()
    for name, record in publish(Experiment(args.config)).items():
        print(name, record["sync_status"], record.get("url"))
