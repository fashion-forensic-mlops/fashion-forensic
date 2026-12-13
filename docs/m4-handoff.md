# M4 handoff

Use the [model card](m4-model-card.md) for the frozen H6/W4 pair, local inference and Registry commands. The [tracking notes](m4-tracking.md) record the W&B source versions and the separate H12 validation candidate. The earlier stage 2 review predates approval of N=12 and the subsequent H12 sales fit.

## M1 training

Run from the repository root with the project Python 3.11 environment active. Use the [Windows CUDA 12.6 dependency lock](../requirements-coldstart-h12-win-py311.txt). The installed environment uses Python 3.11.18, PyTorch and torchvision for image features, and scikit-learn, LightGBM and scikit-survival for fitting. Use the corresponding PyTorch CPU packages in a separate CPU environment.

Restore the DVC snapshot for the article splits, weekly sales panel and processed image mapping. Keep configs/splits.yaml and configs/images.yaml from the same snapshot. Restore the trusted local archive at reports/coldstart, including audit.json, cache/features.joblib, the audited embedding chunks and cache/weights/resnet18-f37072fd.pth. The command checks the data and embeddings against the archive and reuses its verified train-fitted PCA. Sales H6 and lifecycle W4 use their original chronological train and validation cohorts. The recipe is [coldstart_train.yaml](../configs/coldstart_train.yaml).

~~~powershell
python -B src/coldstart/train.py fit --task both --run-dir reports/coldstart_runs/m1-v01
~~~

Use a fresh run directory each time. The `--task` option also accepts `sales` or `lifecycle`. A successful fit prints `COMPLETE` and writes `manifest.json`, a validation CSV, a validation bundle and a candidate bundle for each requested task. The manifest records the code, tree state, versions, configuration, DVC and feature identities, cohort counts and output checksums. The training command uses validation scores to select each candidate. Final performance for the frozen pair comes from the archived held-out results in the model card.

~~~powershell
python -B src/coldstart/train.py replay --run-dir reports/coldstart_runs/m1-v01
python -B src/coldstart/train.py replay
~~~

The first command verifies the checksums, reloads the fitted objects and compares saved validation metrics. The second verifies the frozen H6/W4 validation bundles and reports the location of their saved held-out results. Both are read-only. For a sampled smoke run, add `--max-articles-per-split 128` to `fit` and choose a fresh directory. A sampled run is labeled in its manifest.

## M6 batch sales export

From the repo root, activate the project Python environment. Restore the trusted `reports/coldstart/artifacts/sales-candidate.joblib` from the frozen H6 MLP v02 project export (`sales:v0`, run `bybhem1j`), the archived image schema and ResNet-18 weights listed in the [model card](m4-model-card.md). The input CSV needs `article_id,first_sale_date,image_path`. Use `YYYY-MM-DD` dates and readable local image paths. Relative paths are resolved from the input CSV's directory. The CLI pads numeric IDs to ten digits. For the DVC cohorts, `--catalog` also checks the canonical IDs against the snapshot.

~~~powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
$handoff = "..\m6_artifacts"
$actuals = "..\m6_private_actuals"
python -B -m coldstart.prepare_h6_handoff --output $handoff --actuals-dir $actuals
python -B -m coldstart.batch_sales --catalog ".\data\processed\article_splits.parquet" `
    --articles "$handoff\reference_articles.csv" --output "$handoff\reference_predictions.csv" `
    --articles "$handoff\replay_articles.csv" --output "$handoff\replay_predictions.csv"
python -B -m coldstart.verify_h6_handoff --split validation --archive ".\reports\coldstart" `
    --articles "$handoff\reference_articles.csv" --predictions "$handoff\reference_predictions.csv" `
    --actuals "$actuals\reference_actuals.csv"
python -B -m coldstart.verify_h6_handoff --split test --archive ".\reports\coldstart" `
    --articles "$handoff\replay_articles.csv" --predictions "$handoff\replay_predictions.csv" `
    --actuals "$actuals\replay_actuals.csv"
~~~

Use fresh output paths outside Git. The export uses exactly `article_id,week_start,y_pred`. Each successful article has six rows starting on the Monday of its first-sale week. Read with `pd.read_csv(path, dtype={"article_id": "string"}, parse_dates=["week_start"])`. Set the ID column to text when importing into Excel, since numeric inference can change `0289834016` to `289834016` even when the CSV has the correct ID. Failures are reported by ID on stderr. An export with rejected inputs returns code 2 and keeps the successful articles.

The preparation command uses the original H6 cohorts and exclusive label cutoffs. Reference is validation through the 2020-03-15 cutoff (8,514 eligible articles). Replay is test through the 2020-09-23 cutoff (8,865). Both require six observed weeks and a photo from the archived DVC image snapshot. The batch reads already processed DVC photos using the archived encoder path. Verification joins on article and Monday, retains genuine zero-sales weeks, and computes WAPE over six-week article totals.

Send M6 only `reference_predictions.csv` and `replay_predictions.csv` with the row counts and WAPE. Keep article manifests and weekly actuals local.

Run the original H6 validation baseline separately with `python -B -m coldstart.verify_h6_baseline`. It compares the frozen model's six-week predictions with the matching archived validation targets. Restore the DVC inputs and feature cache listed under [M1 training](#m1-training), plus `frozen_selection.json`, `horizon_decision.json`, and `sales_validation.csv` from the H6 archive. The batch export takes no sales actuals.

## Notebook replay

Use the **Python (fashion-forensic)** kernel. Run each notebook from the top with its default settings. Restore reports/coldstart and the separate reports/coldstart_h12 evidence, including the saved horizon predictions and the sales-h12-v01 bundle. For the similarity panel, provide the local H&M images or ZIP through FASHION_FORENSIC_RAW if needed.

- [03 Horizon](../notebooks/03_coldstart_horizon.ipynb) reproduces the H1–H12 study from saved validation predictions.
- [04 Sales](../notebooks/04_sales_forecast.ipynb) replays H6 and the new H12 candidate on their respective validation cohorts.
- [05 Lifecycle](../notebooks/05_product_lifecycle.ipynb) replays W4 using the frozen candidates.
- [06 Similarity](../notebooks/06_similarity_demo.ipynb) verifies cosine retrieval from an earlier-dated training catalog and displays the frozen H6/W4 inference example.

DVC and CI integration belong to M1. The current DVC pipeline prepares data through build_forecasting_dataset. Keep notebook output, data, cache, images, weights, trained artifacts and W&B run directories in local storage.
