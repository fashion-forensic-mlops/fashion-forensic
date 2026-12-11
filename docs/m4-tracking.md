# M4 experiment tracking

Use the repository-relative paths below with the original local evidence restored. Keep the raw data, archive, notebook outputs, W&B working files and model binaries out of Git. All recorded models use seed 42. The DVC lock SHA-256 is `09740458f807a06523f823c3c86382e47a9bde45fb0eb1b7295b81e3952ae725`. The current lock and the saved evidence agree. DVC owns the data preparation stages. Changes to the shared DVC or CI pipeline stay with M1.

## Frozen H6 and W4

The original preparation recorded Git HEAD `166a795b660aa7c2a19e7bb442124d39d0c0ded2`. The saved Git status shows a dirty tree with 3 modified and 9 untracked entries. Reconstruct this run from the trusted local archive, frozen selection and original private `configs/coldstart.yaml`. The commit SHA alone does not identify the code that ran. The validation and test values below are archived results.

| Candidate | Selection metric on validation | Held-out metric | W&B project artifact |
| --- | --- | --- | --- |
| Sales H6 MLP v02 | Total WAPE 89.322% | Total WAPE 90.198% | [sales:v0](https://wandb.ai/erlimaxel-binus-university/fashion-forensic-coldstart/artifacts/model/fashion-forensic-coldstart-sales/v0), [run bybhem1j](https://wandb.ai/erlimaxel-binus-university/fashion-forensic-coldstart/runs/bybhem1j) |
| Lifecycle W4 Neural Survival v01 | C-index 0.651532 | C-index 0.663326 | [lifecycle:v0](https://wandb.ai/erlimaxel-binus-university/fashion-forensic-coldstart/artifacts/model/fashion-forensic-coldstart-lifecycle/v0), [run 1ypzhqq6](https://wandb.ai/erlimaxel-binus-university/fashion-forensic-coldstart/runs/1ypzhqq6) |

The previous server audit matched all 15 archived run IDs, configurations, numeric metrics and run states. It verified source artifact digests `84d792c319af18e24c675253088b7dbc` for sales and `1f466ebdd51b52a795e9a61416a14a1e` for lifecycle. The fresh-process check using downloads of both exact project versions reproduced all compared outputs for the fixed validation example. See `reports/coldstart_h12/{original_runs_audit,source_versions,source_reload}.json`. The retrospective reports [H6 sales](https://wandb.ai/erlimaxel-binus-university/fashion-forensic-coldstart/runs/ebcdadea225cf226) and [W4 lifecycle](https://wandb.ai/erlimaxel-binus-university/fashion-forensic-coldstart/runs/1bd31e20d0b86e60) are separate reporting runs.

## H12 horizon study and sales candidate

The [LightGBM horizon study](https://wandb.ai/erlimaxel-binus-university/fashion-forensic-coldstart/runs/bac78103dc440260) used `configs/coldstart_h12.yaml`, the maximum-window cohort of 61,701 train and 5,941 validation articles, and 60 boosting rounds per target week. H12 was selected with validation WAPE 90.553%. The previous W&B readback verified all 12 horizon scores and 720 train/validation MAE pairs. The local `reports/coldstart_h12/experiment_plan.json` records model parameters, DVC output identities and source file hashes. `horizon_decision.json` records the code HEAD, input fingerprints, selection and output hashes. Use those source hashes to identify the earlier implementation.

The separate [sales notebook](../notebooks/02_sales_forecast.ipynb) compared eight H12 configurations on the same 61,701 train and 5,941 validation articles. It selected MLP v02 with validation total WAPE **87.483%**, total MAE **163.698**, and mean weekly MAE **15.277**. The train-mean baseline was 99.623% WAPE. This comparison used validation only. H6 remains the target for the demo and has a different validation cohort.

The local candidate lives in `reports/coldstart_h12/artifacts/sales-h12-v01/`. Its `manifest.json` records the estimator spec, package versions, cohort fingerprints, DVC lock, feature bundle and upstream horizon plan. That upstream plan records HEAD `166a795b660aa7c2a19e7bb442124d39d0c0ded2`. The sales fit's pre-run Git status shows a dirty tree, with 3 modified and 75 untracked entries, including the notebook and cold-start modules. The sales manifest omits its own fitting HEAD and complete source snapshot. M4 verified all three saved file digests against the manifest before handoff.

| Local file | SHA-256 |
| --- | --- |
| `manifest.json` | `cad3d622c95864171c96ce5aa1c9c292257b50ee3a62a9fbeb8dfda4af0da035` |
| `sales-candidate.joblib` | `505e32f1b63b9c769d7775e596a6d35cbf5a4d0a9350a75d7386b79b848e7ff8` |
| `sales-validation.joblib` | `e4ebe5afd23e0f50ae4a42a3f752d6fb80767d13bef01b6052ef67015c859d4d` |
| `sales_validation.csv` | `7fbc45c93d8978295d9baec6f26c12022b65d5c43aaa5cfcc4c23b0feb4eba30` |

The prior W&B report covers the LightGBM horizon study. A read-only project check for this handoff found 18 visible runs. The five runs linked above were still finished. Both project `v0` artifacts retained their recorded digests and aliases. The check found no sales run with H12 in its name or in the inspected horizon fields. Neither visible model version contained a file matching the H12 candidate digest. The H12 MLP and its manifest remain local. The check created no runs, uploads, or aliases.

**Registry.** These project artifacts are separate from organization Registry entries. The previous access audit could not see either target collection. This handoff claims no Registry link or alias changes.
