#fashion-forensic

## M5 prediction service

M5 exposes the frozen M4 H6/W4 predictor through FastAPI. The Docker image contains the
service and a small upload demo. Model binaries and the historical visual catalog stay in a
mounted bundle outside the image. The local demo uses the available M4 W&B project artifacts
at version `v0`; production Registry references are still pending.

### Bundle the M4 model

The serving bundle directory contains:

```text
artifacts/sales-candidate.joblib
artifacts/lifecycle-candidate.joblib
artifacts/input_output_schema.json
cache/visual_catalog.joblib
cache/weights/resnet18-f37072fd.pth
model_bundle.json
```

Use the two M4 candidate files, image schema, and visual catalog from the handoff, plus the
ResNet-18 checkpoint named in that schema. In the current handoff, the
`resnet18-f37072fd.pth` entry is an extracted folder; serving needs the actual `.pth`
checkpoint file. Download that exact file from the schema's official PyTorch URL and check
its SHA-256 against the schema before bundling. Record the W&B project artifact versions as
provenance; they are not Registry production references:

```powershell
python -m serving.prepare_model_bundle `
  --sales-candidate "<path-to-sales-candidate.joblib>" `
  --lifecycle-candidate "<path-to-lifecycle-candidate.joblib>" `
  --input-schema "<path-to-input_output_schema.json>" `
  --visual-catalog "<path-to-visual_catalog.joblib>" `
  --resnet-weights "<path-to-resnet18-f37072fd.pth>" `
  --sales-model-ref "https://wandb.ai/erlimaxel-binus-university/fashion-forensic-coldstart/artifacts/model/fashion-forensic-coldstart-sales/v0" `
  --lifecycle-model-ref "https://wandb.ai/erlimaxel-binus-university/fashion-forensic-coldstart/artifacts/model/fashion-forensic-coldstart-lifecycle/v0" `
  --output "reports/serving-bundle"
```

The bundle command copies only those five files and writes their SHA-256 checksums plus
both artifact references to `model_bundle.json`. It refuses to overwrite a nonempty output
directory. Keep the bundle outside Git.

### Run locally

Use the project Python 3.11 environment and install the serving dependencies:

```powershell
pip install -r requirements-serving.txt
$env:PYTHONPATH = (Resolve-Path .\src).Path
$env:FASHION_FORENSIC_MODEL_DIR = (Resolve-Path .\reports\serving-bundle).Path
python -m uvicorn serving.api:app --host 127.0.0.1 --port 8000
```

Open a second terminal and run the Streamlit demo:

```powershell
$env:FASHION_FORENSIC_API_URL = "http://127.0.0.1:8000"
streamlit run serving/demo.py --server.port 8501
```

The API docs are at `http://127.0.0.1:8000/docs`. `GET /health/live` reports process
liveness; `GET /health/ready` returns 503 until a valid model bundle is loaded. This local
run does not mark the models as Registry production versions.

### API contract

- `POST /predict` accepts multipart fields `image` and `first_sale_date` (`YYYY-MM-DD`).
  Optional `first_k_sales` is a JSON array form field. A nonempty array returns 422 with
  a clear message while the active H6/W4 model does not support Mode B.
- `POST /predict/batch` accepts repeated `images` files and matching repeated
  `first_sale_dates`, in the same order. It returns a result or an item-level error for
  each upload. Batches are limited to eight images and 8 MiB per image.
- The response includes six weekly sales estimates and their sum, lifecycle survival
  probabilities and median, up to five earlier similar articles, and the redundancy score.
  Internal image paths from the M4 retrieval catalog are omitted.

### Run the local Docker image

Build and run the API plus its built-in upload page on port 7860. The model bundle is
mounted read-only and is never baked into the image:

```powershell
docker build -t fashion-forensic-m5 .
docker run --rm -p 127.0.0.1:7860:7860 `
  --mount "type=bind,source=$((Resolve-Path .\reports\serving-bundle).Path),target=/models,readonly" `
fashion-forensic-m5
```

The built-in form is at `http://localhost:7860/`; Swagger UI is at `/docs`. This starts the
service in development mode using the checksummed local bundle. Live deployment has not
been performed. It requires approved Registry model references and a deployment target.

Only Mode A is supported: product photo plus first observed sale date. The five-week Mode B
history input is explicitly rejected until M4 provides a model trained for it. The active
M4 predictor accepts only the two Mode A inputs.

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
