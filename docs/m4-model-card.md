# Fashion Forensic model card

## Intended use

Use a product photo and its first observed sale date in `YYYY-MM-DD` format to estimate early unit sales, sales duration and visual redundancy. The active pair is **H6 MLP v02** and **W4 Neural Survival v01**. The [M4 tracking notes](m4-tracking.md) cover the separate H12 sales candidate and training provenance.

| Output | Meaning |
| --- | --- |
| Sales H6 | Six nonnegative unit estimates and their sum. The first bin is the Monday–Sunday week containing the first sale and may be partial. |
| Lifecycle W4 | Survival probabilities for weeks 1–51 and the first week with probability at or below 0.5. If the curve remains above 0.5, the API returns a null median and `beyond_week=51`. W4 confirms the end of a trend after four complete zero-sales weeks following the last recorded sale. Insufficient follow-up is right-censored. |
| Similarity | Up to five distinct earlier training products ordered by ResNet-18 cosine similarity. Redundancy is the mean similarity clipped to [0, 1] and multiplied by 100. An empty eligible catalog returns no matches and a null score. |

## Data and performance

The H&M 2018–2020 transaction and image data use a chronological `product_code` split with exclusive label cutoffs of 2019-09-09, 2020-03-15 and 2020-09-23. Image features use ResNet-18 IMAGENET1K_V1, 32 train-fitted PCA components and four cyclical calendar features. Both candidates use seed 42 and were selected on validation before held-out scoring. W4 uses 68,529 training articles and H6 uses 65,332.

| Frozen candidate | Archived validation | Archived held-out test |
| --- | --- | --- |
| H6 MLP v02 | 8,514 articles, total WAPE 89.322%, total MAE 92.937 units, bias −24.462 units | 8,865 articles, total WAPE 90.198%, total MAE 122.607 units, bias −12.044 units |
| W4 Neural Survival v01 | 10,593 articles, C-index 0.651532, 82.57% censored | 11,857 articles, C-index 0.663326, 79.32% censored |

The recorded first sale may follow the true launch. H6 has high forecast error and tends to underpredict. Lifecycle concordance measures risk ranking, and heavy censoring limits evidence about the actual end of a trend. Similarity describes the available historical catalog. Validate these estimates on current data before using them in inventory decisions.

## Load the M5 example

In the project Python 3.11 environment, set `$env:PYTHONPATH = (Resolve-Path .\src).Path` from the repository root. Under `reports/coldstart/`, restore trusted copies of `artifacts/candidate.joblib`, `artifacts/input_output_schema.json`, `cache/visual_catalog.joblib` and `cache/weights/resnet18-f37072fd.pth`. Use the checkout's `configs/images.yaml`. The fixed example also needs `cache/similarity_query.json`, `cache/features.joblib` and the H&M image folder or ZIP. Configure `FASHION_FORENSIC_RAW` if the loader cannot find the image source.

```python
from coldstart.demo_report import validation_query
from coldstart.experiment import Experiment
from coldstart.similarity import ProductPredictor

run = Experiment("configs/coldstart_h12.yaml")
_, photo, date = validation_query(run)
result = ProductPredictor(run.archive, run.repo).predict_product(photo, date)
```

For photo `0289834016` and date **2020-03-07**, the archived CUDA example predicts **[0.000, 3.897, 6.671, 8.510, 9.466, 9.743]** units, **38.287** in total, and a median duration of **23 weeks**. The redundancy score is **79.391/100**. The five earlier references below are in the order returned by the model.

| Rank | Article ID | First observed sale | Cosine similarity |
| ---: | --- | --- | ---: |
| 1 | `0677970001` | 2018-09-22 | 0.804329 |
| 2 | `0702005001` | 2019-03-15 | 0.795738 |
| 3 | `0720163002` | 2019-03-27 | 0.791500 |
| 4 | `0682138001` | 2018-11-16 | 0.790418 |
| 5 | `0468977006` | 2018-09-21 | 0.787542 |

## W&B project versions

Use the exact project versions below. The prior download check verified their manifests and SHA-256 files, then reproduced the forecast, survival curve and retrieval outputs in a fresh CUDA process. Each contains its fitted transform and model. The ResNet weights and historical image catalog are still local prerequisites. After checking each downloaded model file against the SHA-256 in `reports/coldstart_h12/source_reload.json`, pass the two trusted payloads to `ProductPredictor.from_candidates(sales, lifecycle, run.archive, run.repo)`.

| Candidate | Project artifact version | Source run |
| --- | --- | --- |
| H6 MLP v02 | [fashion-forensic-coldstart-sales:v0](https://wandb.ai/erlimaxel-binus-university/fashion-forensic-coldstart/artifacts/model/fashion-forensic-coldstart-sales/v0) | `bybhem1j` |
| W4 Neural Survival v01 | [fashion-forensic-coldstart-lifecycle:v0](https://wandb.ai/erlimaxel-binus-university/fashion-forensic-coldstart/artifacts/model/fashion-forensic-coldstart-lifecycle/v0) | `1ypzhqq6` |

## Model Registry

The saved organization access check could not see the Model registry or either proposed collection. The verified versions above are available through the W&B project. Registry links for `fashion-forensic-sales` and `fashion-forensic-lifecycle` remain pending.

```powershell
python -B -m coldstart.register --check-access
```

This checks registry visibility only. Once the organization owner confirms access and linking is authorized, use `python -B -m coldstart.register` to check the saved source reload and candidate conflicts. Use `python -B -m coldstart.register --link` to link the verified versions under the candidate alias and record their explicit version identifiers. Use `python -B -m coldstart.register --verify-linked` to download and recheck those recorded links in a fresh process. Read access alone does not verify permission to link.

The preflight and reload compare the project packages against the trusted local candidate exports and the byte-identical historical `configs/coldstart.yaml`. Restore that private config from the original archive for these checks.
