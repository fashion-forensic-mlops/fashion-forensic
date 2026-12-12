from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from monitoring.drift_and_performance import (
    append_history_jsonl,
    evaluate_weekly_batch,
    evaluate_six_week_article_horizons,
    load_history_jsonl,
)
from monitoring.prediction_io import join_predictions_to_actuals, load_prediction_export
from monitoring.retraining_trigger import evaluate_retraining_trigger


def _load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)["monitoring"]


def _generate_synthetic_replay(seed: int = 42) -> tuple[pl.DataFrame, list[tuple[str, pl.DataFrame]]]:
    """Generate synthetic reference + post-cutoff weekly replay batches matching M2 schema."""
    rng = np.random.default_rng(seed)
    n_ref = 300
    ref_df = pl.DataFrame(
        {
            "article_id": [f"art_{i:04d}" for i in range(n_ref)],
            "week_start": [date(2020, 2, 17)] * n_ref,
            "age_week": rng.integers(4, 10, size=n_ref),
            "price": rng.normal(29.9, 6.0, size=n_ref).clip(5.0, 120.0),
            "units_sold": rng.poisson(12.0, size=n_ref).astype(float),
            "y_pred": rng.poisson(12.0, size=n_ref).astype(float),
        }
    )

    replay_weeks = [
        ("2020-03-16", 1.0, 0.0, 0.0),  # COVID window start
        ("2020-07-06", 0.0, 1.0, 0.0),  # Post-COVID normal
        ("2020-07-13", 0.0, 1.0, 0.5),  # Mild drift
        ("2020-07-20", 0.0, 1.0, 1.2),  # Stronger drift
    ]

    batches: list[tuple[str, pl.DataFrame]] = []
    for idx, (wk_str, covid_factor, _, shift) in enumerate(replay_weeks):
        n_cur = 120
        wk_date = date.fromisoformat(wk_str) + timedelta(days=0)
        base_units = rng.poisson(max(2.0, 12.0 - 6.0 * covid_factor), size=n_cur).astype(float)
        # Inject a few stockouts
        base_units[:10] = 0.0
        preds = rng.poisson(12.0, size=n_cur).astype(float)
        batch_df = pl.DataFrame(
            {
                "article_id": [f"art_{idx}_{i:04d}" for i in range(n_cur)],
                "week_start": [wk_date] * n_cur,
                "age_week": rng.integers(4, 10, size=n_cur),
                "price": rng.normal(29.9 + shift * 15.0, 6.0, size=n_cur).clip(5.0, 150.0),
                "units_sold": base_units,
                "y_pred": preds + shift * 5.0,
            }
        )
        batches.append((wk_str, batch_df))

    return ref_df, batches


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M6 monitoring & retraining trigger.")
    parser.add_argument("--config", type=Path, default=Path("configs/monitoring.yaml"))
    parser.add_argument("--mode", choices=["replay", "synthetic"], default="replay")
    parser.add_argument(
        "--predictions",
        type=Path,
        help="M4 CSV/Parquet export with article_id, week_start, and y_pred (required for replay).",
    )
    parser.add_argument("--demo-synthetic", action="store_true", help="Run synthetic replay demo.")
    args = parser.parse_args()

    cfg = _load_config(args.config)
    history_path = Path(cfg["paths"]["history_jsonl"])
    html_path = Path(cfg["paths"]["latest_drift_html"])
    lim_cfg = cfg["known_limitations"]

    use_synthetic = args.demo_synthetic or args.mode == "synthetic"
    if use_synthetic:
        if history_path.exists():
            history_path.unlink()
        ref_df, batches = _generate_synthetic_replay()
        feature_cols = ["age_week", "price"]
        processable_batches = [
            (week_label, batch_df, batch_df.height, 0)
            for week_label, batch_df in batches
        ]
        horizon_metrics = None
        prediction_stats = None
    else:
        if args.predictions is None:
            parser.error("--predictions is required in replay mode; M6 must not use actuals as predictions.")
        panel_path = Path("data/processed/weekly_panel.parquet")
        if not panel_path.exists():
            raise FileNotFoundError(
                f"{panel_path} not found. Run DVC pipeline or pass --demo-synthetic."
            )
        panel = pl.read_parquet(panel_path)
        predictions = load_prediction_export(args.predictions)
        aligned_panel, prediction_stats = join_predictions_to_actuals(panel, predictions)
        label_cutoff = date.fromisoformat(str(cfg["label_cutoff_exclusive"]))
        matched_mask = pl.col("prediction_matched") & pl.col("y_pred").is_not_null()
        ref_df = aligned_panel.filter(
            (pl.col("week_start") < label_cutoff) & matched_mask
        )
        if ref_df.is_empty():
            raise ValueError(
                "No M4 predictions matched actual rows before the exclusive label cutoff; "
                "M6 needs a matched reference batch for drift comparison."
            )
        post_df = aligned_panel.filter(pl.col("week_start") >= label_cutoff)
        weekly_batches = [
            (str(wk), grp)
            for (wk,), grp in post_df.sort("week_start").group_by("week_start", maintain_order=True)
        ]
        processable_batches = []
        for week_label, week_df in weekly_batches:
            matched_week = week_df.filter(matched_mask)
            processable_batches.append(
                (
                    week_label,
                    matched_week,
                    matched_week.height,
                    week_df.height - matched_week.height,
                )
            )
        processable_batches = [batch for batch in processable_batches if batch[2] > 0]
        if not processable_batches:
            raise ValueError(
                "No M4 predictions matched actual replay rows on or after the exclusive label cutoff."
            )
        feature_cols = [column for column in ["age_week"] if column in aligned_panel.columns]
        horizon_metrics = evaluate_six_week_article_horizons(aligned_panel)

    for i, (wk_label, batch_df, matched_rows, unmatched_rows) in enumerate(processable_batches):
        out_html = html_path if i == len(processable_batches) - 1 else None
        record = evaluate_weekly_batch(
            reference_df=ref_df,
            current_df=batch_df,
            feature_cols=feature_cols,
            week_label=wk_label,
            covid_window_start=lim_cfg["covid_window_start"],
            covid_window_end=lim_cfg["covid_window_end"],
            stockout_zero_ratio_threshold=float(lim_cfg["stockout_zero_ratio_threshold"]),
            html_output_path=out_html,
        )
        if prediction_stats is not None:
            record.update(
                {
                    "replay_actual_rows": matched_rows + unmatched_rows,
                    "matched_prediction_rows": matched_rows,
                    "actual_rows_without_prediction": unmatched_rows,
                    "prediction_match_rate": matched_rows / (matched_rows + unmatched_rows),
                    "prediction_export_rows_without_actual": prediction_stats[
                        "predictions_without_actual"
                    ],
                }
            )
            if i == len(processable_batches) - 1:
                record.update(horizon_metrics)
        append_history_jsonl(record, history_path)

    history = load_history_jsonl(history_path)
    decision = evaluate_retraining_trigger(
        history=history,
        baseline_val_wape=float(cfg["baseline_val_wape"]),
        drift_share_threshold=float(cfg["drift_share_threshold"]),
        consecutive_drift_runs=int(cfg["consecutive_drift_runs"]),
        wape_degradation_threshold=float(cfg["wape_degradation_threshold"]),
    )

    print(f"Processed {len(processable_batches)} weekly batch(es). History saved to {history_path}.")
    if prediction_stats is not None:
        print(
            "Prediction alignment: "
            f"{prediction_stats['predictions_with_actual']}/{prediction_stats['exported_prediction_rows']} "
            "export rows matched actuals; "
            f"{prediction_stats['predictions_without_actual']} prediction row(s) had no actual."
        )
        print(
            f"H6 complete horizons={horizon_metrics['horizon_complete_articles']}/"
            f"{horizon_metrics['horizon_candidate_articles']}, "
            f"total WAPE={horizon_metrics['horizon_total_wape']}"
        )
        latest_wape = decision["latest_horizon_wape"]
        print(f"Latest drift_share={decision['latest_drift_share']:.3f}, H6_total_wape={latest_wape}")
    else:
        print(
            f"Latest drift_share={decision['latest_drift_share']:.3f}, "
            f"clean_wape={decision['latest_clean_wape']}"
        )
    for reason in decision["reasons"]:
        print(f"Trigger reason: {reason}")
    print(f"RETRAIN_TRIGGERED={'true' if decision['retrain'] else 'false'}")


if __name__ == "__main__":
    main()
