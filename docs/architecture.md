# MLOps Architecture Design Document

> **Instructions:** Complete each section below as you implement Milestones 1–4. Replace all `<!-- TODO: ... -->` placeholders with your concrete implementation choices, model comparison results, and Grafana evidence.

---

## 1. End-to-End System Architecture

```mermaid
flowchart LR
    Raw["Parquet Splits (T0 / T1 / T2)"] --> Spark["PySpark Feature Engineering"]
    Spark --> MinIO[("MinIO: feast-offline")]
    MinIO --> Feast["Feast Feature Store"]
    Feast --> Redis[("Redis Online Store")]
    Feast --> Train["02_train_model.py (Temporal Split)"]
    Train --> MLflow["MLflow Tracking & Registry (@champion)"]
    MLflow --> MinIOArt[("MinIO: mlflow artifacts")]
    MLflow --> Infer["03_batch_inference.py"]
    Raw --> Infer
    Infer --> Preds["Predictions Parquet (T1 / T2)"]
    Preds --> Monitor["04_drift_monitoring.py (Evidently 0.7)"]
    Monitor --> Pushgw["Prometheus Pushgateway"]
    Pushgw --> Prom["Prometheus"]
    Monitor --> PG[("Postgres: mlops_monitoring.drift_runs")]
    Prom --> Grafana["Grafana Dashboard & Alerts"]
    PG --> Grafana
```

---

## 2. Feast Point-in-Time Join & Leakage Prevention (Milestone 1)

Spark partitions by `emp_id` and orders each employee's daily records by `event_timestamp`.
The 7-day window uses `rowsBetween(-6, 0)` and the 30-day window uses `rowsBetween(-29, 0)`.
Each includes the current observation and earlier observations from that employee.

Feast joins on `emp_id` and selects features available at each T0 row's `event_timestamp`.
The `created_timestamp` field records when the feature row was built and breaks ties between
records with the same event time. The feature build wrote 211,051 offline rows, checked a
historical sample against Spark, and verified the latest value for a sample employee in Redis.

- **Offline Store URI:** `s3://feast-offline/features/employee_churn_features.parquet`
- **Online Store:** Redis (`redis:6379`)
- **Rolling features** include 7- and 30-day mean hours, 7-day overtime count, 30-day weekend-work count, and 30-day mean billable ratio.

---

## 3. Experiment Comparison & Champion Promotion Policy (Milestone 2)

The notebook and training script compare Logistic Regression and LightGBM on the same
chronological holdout. Both use a fixed break-even threshold of €2,000 / €15,000 and log
validation metrics, feature importance, and the model signature to MLflow.

| Model | Temporal Split Cutoff | Validation ROC-AUC | Validation F1 | Business Profit (EUR) | Promoted to `@champion`? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `2026-05-15` | 0.8559 | 0.1517 | €736,000 | No |
| LightGBM (Challenger) | `2026-05-15` | 0.8240 | 0.1669 | €1,127,000 | Existing LightGBM v1 retained on a tie |

- **Promotion gate** uses validation profit: €13,000 per true positive minus €2,000 per
  false positive. If no champion exists, the best candidate is registered. An existing
  champion keeps the alias unless a candidate strictly exceeds its recorded profit.

---

## 4. Drift Monitoring, Alert Thresholds & Incident Diagnosis (Milestones 3–4)

Batch inference loads the MLflow champion by registry alias and records the model version in
each output. The monitoring job scores the T0 reference with that same version before computing
prediction drift, so the comparison uses a single model.

| Batch | Dataset Drift Detected | Drifted Features Share | Prediction Drift PSI | `enps_score` Missing Ratio | Mean `daily_hours` | Mean Predicted Churn Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `T1_normal` | Stable | 12.50% | 0.0333 | 0.00% | 5.283 | 0.608% |
| `T2_drift` | Drift alert | 18.75% | 0.1008 | 15.00% | 7.396 | 0.662% |

The daily-hours PSI rose from 0.0043 in T1 to 4.4115 in T2. The T2 seed raises mean daily
hours by 40% and injects 3,117 missing eNPS values. The model imputes missing values inside
its scoring pipeline, while the scored Parquet preserves the original eNPS nulls for
monitoring. In production, investigate the survey ingestion failure and verify the hours
shift before deciding whether retraining is warranted.

### Monitoring Evidence

Pushgateway had a drift value of 0 for T1 and 1 for T2. Grafana's aggregate **Dataset
Drift Detected** and **Upstream eNPS Missing Values Spike** alerts were active. The
corresponding summaries were verified in `mlops_monitoring.drift_runs`. The two local
Evidently reports are `reports/drift_T1_normal.html` and `reports/drift_T2_drift.html`.
Grafana screenshots are pending.
