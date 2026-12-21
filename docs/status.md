\# Repo and CI status (T3 — M1 half)



Last checked: 2026-12-20

Owner: M1



\## Workflows on main



| File | Trigger | What it does | Notes |

|------|---------|--------------|-------|

| `.github/workflows/ci.yml` | \[check file] | \[tests/lint] | \[required check?] |

| `.github/workflows/monitoring.yml` | schedule `0 2 \* \* 1`, `workflow\_dispatch` (`real`/`synthetic`) | Restores prior history, `dvc pull data/processed/weekly\_panel.parquet`, runs real replay or synthetic demo, uploads reports/state artifacts | Verified via Run #4 |



\## Monitoring verification



\- Run #4: https://github.com/fashion-forensic-mlops/fashion-forensic/actions/runs/50591782740

\- Branch: `main` at `5b48208`, mode `real`, status Success

\- DVC R2 pull works with GitHub Secrets `AWS\_ACCESS\_KEY\_ID` and `AWS\_SECRET\_ACCESS\_KEY` (values not stored in repo)

\- Processed batches: 28

\- `latest\_horizon\_wape`: 0.9019766981447922 (limit 1.027203; baseline 0.89322)

\- `retrain\_triggered`: true — drift share 1.0 > 0.30 for 2 consecutive runs

\- Artifacts: `m6-monitoring-reports`, `m6-monitoring-state`

\- Next scheduled run: Monday 02:00 UTC; can restore state from Run #4



\## Branch protection



\- `main` protected: \[yes/no]

\- PR review required: \[yes/no]

\- Required status checks: \[list or none]

\- Force push blocked: \[yes/no]



\## Known gaps / risks



\- `data/monitoring\_inputs/reference\_predictions.csv` and `replay\_predictions.csv` are committed in git (violates no-data-in-git rule); workflow currently reads them from repo.

\- Image-embedding drift not covered; prediction exports lack embeddings.

\- Retraining trigger only logs warning; no train/registry/promote yet (blocked on T5 + M4 W\&B Registry).

\- Node.js 20 deprecation warning on `actions/checkout@v4`, `setup-python@v5`, `upload-artifact@v4`.

\- W\&B audit (T3 M4 half) pending.

