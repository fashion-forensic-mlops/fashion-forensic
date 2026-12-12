# -fashion-forensic

## M6 monitoring replay

Replay uses an M4 prediction export with the columns `article_id`, `week_start`, and `y_pred`.
The CSV or Parquet export is joined to `data/processed/weekly_panel.parquet` on
`article_id` and `week_start`; `units_sold` remains the actual value. Numeric article IDs
shortened by CSV export are padded to the ten digit Fashion ID format. Dates may use
`YYYY-MM-DD` or `M/D/YYYY`, and `week_start` must be a Monday.

From the repository root, run:

```powershell
python -m monitoring.run_monitoring --predictions "C:\path\to\h6_example_predictions.csv"
```

The weekly history records rows without matching predictions as unmatched. H6 WAPE is
calculated after summing actuals and predictions across each article's complete six week
horizon (`age_week` 0 through 5), then comparing article totals. Incomplete horizons are
reported and excluded from H6 WAPE. The retraining threshold compares this metric with
the M4 validation baseline of 0.89322. Use `--demo-synthetic` only for the synthetic demo.
