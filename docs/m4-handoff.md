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

## Notebook replay

Use the **Python (fashion-forensic)** kernel. Run each notebook from the top with its default settings. Restore reports/coldstart and the separate reports/coldstart_h12 evidence, including the saved horizon predictions and the sales-h12-v01 bundle. For the similarity panel, provide the local H&M images or ZIP through FASHION_FORENSIC_RAW if needed.

- [03 Horizon](../notebooks/03_coldstart_horizon.ipynb) reproduces the H1–H12 study from saved validation predictions.
- [04 Sales](../notebooks/04_sales_forecast.ipynb) replays H6 and the new H12 candidate on their respective validation cohorts.
- [05 Lifecycle](../notebooks/05_product_lifecycle.ipynb) replays W4 using the frozen candidates.
- [06 Similarity](../notebooks/06_similarity_demo.ipynb) verifies cosine retrieval from an earlier-dated training catalog and displays the frozen H6/W4 inference example.

DVC and CI integration belong to M1. The current DVC pipeline prepares data through build_forecasting_dataset. Keep notebook output, data, cache, images, weights, trained artifacts and W&B run directories in local storage.
