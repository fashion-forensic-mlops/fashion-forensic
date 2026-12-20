#fashion-forensic

## M6 monitoring replay

Replay takes separate M4 prediction exports for the reference and replay article cohorts.
Each CSV or Parquet file has `article_id`, `week_start`, and `y_pred`. M6 joins each to
`data/processed/weekly_panel.parquet` on `article_id` and `week_start`; `units_sold` stays
the actual value. Numeric IDs shortened by CSV export are padded to ten digits. Dates may
use `YYYY-MM-DD` or `M/D/YYYY`, and `week_start` must be a Monday.

Build the M4 article inputs from the same DVC snapshot as the weekly panel and image
mapping. Use the eligible, image-covered `validation` cohort for reference and the
eligible, image-covered `test` cohort for replay. Both cohorts require all six actual H6
weeks; their exclusive label cutoffs are 2020-03-15 and 2020-09-23, respectively. Preserve
`article_id` as a string and provide local image paths to the M4 batch exporter.

The repository contains frozen M4 integration exports under `data/monitoring_inputs/`.
Pull the matching DVC actual panel and run the same inputs used by GitHub Actions:

```powershell
dvc pull data/processed/weekly_panel.parquet
python -m monitoring.run_monitoring `
  --reference-predictions "data/monitoring_inputs/reference_predictions.csv" `
  --replay-predictions "data/monitoring_inputs/replay_predictions.csv"
```

H6 WAPE is calculated only on replay: sum actuals and predictions across each article's
complete six-week horizon (`age_week` 0 through 5), then compare article totals. Incomplete
horizons are reported and excluded. The retraining threshold compares this result with the
M4 validation baseline of 0.89322. Use `--demo-synthetic` only for the synthetic demo.
The weekly real replay, state artifact, and retraining boundary are documented in
[M6 operations](docs/m6-operations.md).
