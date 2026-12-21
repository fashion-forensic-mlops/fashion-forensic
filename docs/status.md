# Repo and CI status (T3 — M1 half)

Last checked: 2026-12-21
Owner: M1

## Workflows on main

| File | Trigger | What it does | Notes |
|------|---------|--------------|-------|
| `.github/workflows/ci.yml` | `push` / `pull_request` to `main` | Installs `ruff` + `pytest`; runs `ruff check .` | Does **not** run `pytest` yet; does not install project dependencies |
| `.github/workflows/monitoring.yml` | schedule `0 2 * * 1`, `workflow_dispatch` (`real`/`synthetic`) | Restores prior history, `dvc pull` for `weekly_panel.parquet` + monitoring prediction CSVs, runs real replay or synthetic demo, uploads reports/state artifacts | Verified via Run #4; DVC pull updated for DVC-tracked CSVs |

## Monitoring verification

- Run #4: https://github.com/fashion-forensic-mlops/fashion-forensic/actions/runs/50591782740
- Branch: `main` at `5b48208`, mode `real`, status Success
- DVC R2 pull works with GitHub Secrets `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` (values not stored in repo)
- Processed batches: 28
- `latest_horizon_wape`: 0.9019766981447922 (limit 1.027203; baseline 0.89322)
- `retrain_triggered`: true — drift share 1.0 > 0.30 for 2 consecutive runs
- Artifacts: `m6-monitoring-reports`, `m6-monitoring-state`
- Next scheduled run: Monday 02:00 UTC; can restore state from Run #4
- Monitoring prediction CSVs moved from git to DVC in `003dad9`; workflow DVC pull updated in `chore/remove-ests` PR

## Branch protection

- `main` protected: [fill after checking Settings → Branches]
- PR review required: [yes/no]
- Required status checks: [Basic CI / build or none]
- Force push blocked: [yes/no]

## Known gaps / risks

- `ci.yml` installs `pytest` but does not run tests; fix pending.
- Image-embedding drift not covered; prediction exports lack embeddings (M4 delivered PCA32 image features — check usability for monitoring).
- Retraining trigger only logs warning; no train/registry/promote yet (blocked on T5 + M4 W&B Registry).
- Node.js 20 deprecation warning on `actions/checkout@v4`, `setup-python@v5`, `upload-artifact@v4`.
- W&B audit (T3 M4 half): archive received (18 runs, 0 sweep IDs, production alias unverified); live host/access confirmation pending.