# Reproduction Run: 2026-12-29

Independent end-to-end rerun of Milestones 1–4 on commit `811f2d4`, starting from an empty MLflow registry and freshly rebuilt T0/T1/T2 files. It reproduces the **EUR 48,000** outreach profit reported in [architecture.md](architecture.md).

## Why the data was rebuilt

Parquet files seeded before `60658ff` backfilled eNPS and survey answers from future responses. Models trained on those files give a different result (EUR 39,000 for the same candidate). Rerun `seed-data` after pulling that fix, before comparing any profit figures. The landing files do not need to be downloaded again.

## Environment

- Windows 11, Docker with 3.5 GB of memory, real R2 landing data (`"mode": "from_landing"`, seed 42)
- `pytest`: 50 passed. `ruff check` and `ruff format --check`: clean

The default MLflow server (4 workers plus job runners) used about 2.2 GB here, and earlier training attempts on this machine failed. For this run a local Compose override, not committed, set `--workers 1` and `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false`. MLflow then used about 0.4 GB. Pipeline code was unchanged.

## Milestone 1: features

- 211,051 rows written to MinIO, unique per employee and day, with no null rolling features
- Historical join on a 5,000-row sample matches Spark
- 4,973 rows queried one second before their snapshot returned the previous day's features
- Redis holds 1,200 employee keys

## Milestone 2: training

Train: 123,943 rows before 2026-04-15. Validation: 52,617 rows from 2026-05-15.

| Model | ROC AUC | F1 | Outreach profit (EUR) | TP / FP |
| :--- | ---: | ---: | ---: | ---: |
| LogisticRegression | 0.8529 | 0.1348 | 12,000 | 4 / 20 |
| LightGBM | 0.7814 | 0.0034 | -18,000 | 0 / 9 |
| LightGBM_Calibrated | 0.8072 | 0.0815 | -11,000 | 1 / 12 |
| **LogisticRegression_Contender** | **0.8529** | **0.1931** | **48,000** | **10 / 41** |

The contender also led on the 40,440 rows with complete follow-up (EUR 50,000). It was promoted to `@champion` as v1, run ID `f494a3cba7684b2c900ba412f4f25a20`, at 11:24:59 UTC.

## Milestones 3 and 4: scoring and monitoring

| Metric | T1_normal | T2_drift |
| :--- | ---: | ---: |
| Rows scored / NaN predictions | 20,781 / 0 | 20,781 / 0 |
| Mean predicted probability | 0.0152 | 0.0178 |
| Flagged rows (employees) | 223 (20) | 309 (34) |
| `daily_hours` PSI | 0.0043 | 4.4115 |
| Prediction PSI | 0.0049 | 0.0033 |
| Drifted columns | 2 of 16 | 3 of 16 |
| Missing `enps_score` | 0% | 15.0% (3,117) |
| Status | STABLE | DRIFT ALERT |
| Grafana rules | 2 normal | 2 firing |
| `evaluated_at` (UTC) | 11:28:36 | 11:35:54 |

The PSI of `enps_score` in T2 is only 0.0485, below the drift threshold. The drift check alone would have missed the 15% of lost survey answers, so the separate missing-value alert is needed.
