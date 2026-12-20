# M6 Monitoring Operations

## Real M4 replay

The committed files in `data/monitoring_inputs/` are the frozen M4 integration fixtures. Each export has `article_id,week_start,y_pred`. M6 preserves string article IDs, checks that `week_start` is Monday, and joins predictions to `data/processed/weekly_panel.parquet` by article and week. `units_sold` is used only as the actual label.

The weekly panel is DVC tracked. For a local replay, pull the panel and run:

```powershell
dvc pull data/processed/weekly_panel.parquet
python -m monitoring.run_monitoring `
  --reference-predictions data/monitoring_inputs/reference_predictions.csv `
  --replay-predictions data/monitoring_inputs/replay_predictions.csv
```

The workflow runs this real replay on its Monday 02:00 UTC schedule. A manual run can select `real` or `synthetic`; the synthetic choice is for the demo only. For the real choice, GitHub Actions needs read access to the DVC R2 remote. It accepts the standard `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` names, plus the DVC/R2 aliases used in `.github/workflows/monitoring.yml`. Organization secrets work when the organization policy grants this repository access.

Each run uploads the Evidently HTML report, the history JSONL, and `latest_retraining_decision.json`. Real runs also save the JSONL history as the `m6-monitoring-state` artifact. The next real run restores the prior successful state. History keeps one latest record per `week_label`, so replaying the frozen backtest does not inflate the consecutive-drift count with duplicate weeks.

## Replay evidence

The verified H6 replay joined all 51,084 reference rows and all 53,190 replay rows to actuals. It evaluated 8,865 complete six-week replay horizons and reported total WAPE **0.90198** against the validation baseline **0.89322**. That is below the WAPE trigger limit of 1.02720. The retraining trigger was raised by two consecutive weekly batches with drift share **1.00**.

These are historical H&M observations through 2020. The scheduled workflow reproduces this fixed backtest; it does not receive newly observed 2026 sales or fresh M4 prediction exports.

## Retraining boundary

M6 records a retraining decision and its reasons. It does not currently fit or register a new model. T15 still needs the M1 image/feature training inputs and authorized W&B Registry collections and aliases. The M4 model card records Registry linking as pending. Until those prerequisites are available, a `RETRAIN_TRIGGERED=true` result is an auditable handoff for retraining, not a staging registration or production promotion.
