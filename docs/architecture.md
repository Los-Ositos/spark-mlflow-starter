# MLOps Architecture Design Document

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

1. **Leak-Free PySpark Window Definitions (`feature_repo/features.py` & `src/01_build_features.py`):**
   - Rolling behavioral features are partitioned by `emp_id` and ordered chronologically by `event_timestamp` using `Window.partitionBy("emp_id").orderBy("event_timestamp")`.
   - The `7d` window uses `rowsBetween(-6, 0)` and the `30d` window uses `rowsBetween(-29, 0)` (bounded strictly to the current and preceding daily snapshots so future rows are never visible).
2. **Feast Configuration (`feature_repo/features.py` & `feature_repo/feature_store.yaml`):**
   - **Entity:** `emp_id` (`ValueType.STRING`).
   - **Offline `FileSource`:** `s3://feast-offline/features/employee_churn_features.parquet` (`s3_endpoint_override=S3_ENDPOINT_URL`, `timestamp_field="event_timestamp"`, `created_timestamp_column="created_timestamp"`).
   - **FeatureView:** `employee_churn_features` (`ttl=timedelta(days=365)`, `online=True`), materialized to Redis (`redis:6379`) via `store.materialize(...)`.
3. **Point-in-Time Join & Verification (`src/01_build_features.py`):**
   - Calling `store.get_historical_features(entity_df=..., features=...)` joins each entity timestamp strictly against the latest feature row with `feature.event_timestamp <= entity.event_timestamp` (never future rows).
   - **Verified on 200-day R2 `T0` (`211,051` rows):** `verify_offline_table` confirmed `211,051` unique `(emp_id, event_timestamp)` rows with zero NULLs; `verify_historical` matched Spark on `5,000` sampled rows; `verify_no_future_leakage` verified across `4,973` rows queried at `t - 1s` that Feast returned the previous day's features (`0` leaked rows); `store.get_online_features(...)` returned live Redis values (`EMP_0001`: `avg_daily_hours_7d = 5.5`).

- **Offline Store URI:** `s3://feast-offline/features/employee_churn_features.parquet`
- **Online Store:** Redis (`redis:6379`)
- **Rolling Features Implemented:** `avg_daily_hours_7d`, `avg_daily_hours_30d`, `overtime_days_7d`, `weekend_work_days_30d`, `avg_billable_ratio_30d` (plus `created_timestamp`).

---

## 3. Experiment Comparison & Champion Promotion Policy (Milestone 2)

Both candidate model families are explored in [`notebooks/sandbox.ipynb`](../notebooks/sandbox.ipynb) and productionized in [`src/02_train_model.py`](../src/02_train_model.py) using a strict chronological split (`cutoff_date = 2026-05-15`) with a **30-day label-horizon embargo** (`--embargo-days 30`) over `211,051` Feast-joined rows:
- **Train (`event_timestamp < 2026-04-15`, 30-day embargo):** `123,943` rows, `1,509` positives (`1.22%`)
- **Validation (`event_timestamp >= 2026-05-15`):** `52,617` rows, `1,016` positives (`1.93%`)
- **Why the 30-Day Embargo Matters:** `churned_within_30d` looks 30 days ahead, so a train row from `2026-05-01` would already "know" departures happening inside the validation window. `temporal_split()` drops the 30 days prior to `cutoff_date` from training. Under this strict leak-free split, uncalibrated trees (`LightGBM`) overfit early-period churners (`TP = 0`), whereas strong L2 regularization + prior-shift calibration (`LogisticRegression_Contender` with `C=0.01`, `class_weight={0: 1.0, 1: 2.0}`) generalizes cleanly (`ROC-AUC = 0.8510`, `EUR 1,258,000` validation profit).
- **Preprocessing & Imputation:** `ColumnTransformer` with `SimpleImputer(strategy="median")` + `StandardScaler()` for numeric features and `OneHotEncoder(handle_unknown="ignore")` for categorical features, wrapped with `FixedThresholdClassifier(threshold=2000/15000)` (`0.1333` break-even probability for retention intervention).

| Model | Temporal Split Cutoff (30d Embargo) | Validation ROC-AUC | Validation F1 | Business Profit (EUR) | Promoted to `@champion`? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `2026-05-15` | `0.8497` | `0.1256` | `567,000` (`TP=87, FP=282`) | No |
| LightGBM (Uncalibrated Baseline) | `2026-05-15` | `0.7675` | `0.0000` | `-164,000` (`TP=0, FP=82`) | No |
| LightGBM_Calibrated (`max_depth=2`, `cv=3`) | `2026-05-15` | `0.8097` | `0.1035` | `495,000` (`TP=65, FP=175`) | No |
| **LogisticRegression_Contender (`C=0.01`, `w=2.0`)** | `2026-05-15` | **`0.8510`** | **`0.2185`** | **`1,258,000` (`TP=234, FP=892`)** | **Yes (`v4`)** |

- **Promotion Gate Logic:** Candidate models are compared by validation `business_profit_eur = (TP * 13_000) - (FP * 2_000)`. `MlflowClient().get_model_version_by_alias("corptech_employee_churn", "champion")` checks for an existing `@champion`: if absent (`RESOURCE_DOES_NOT_EXIST`), the best candidate is registered and assigned `@champion`; if present, a challenger replaces `@champion` only when its `business_profit_eur` strictly exceeds the current champion's logged profit.
- **Observed Gate Behaviour:** The first run registered LightGBM as `@champion` v1. A later re-run of `src/02_train_model.py` produced the same validation profit (`€1,127,000`), so the gate kept v1 instead of registering a new version (a tie is not a strict improvement).

---

## 4. Drift Monitoring, Alert Thresholds & Incident Diagnosis (Milestones 3–4)

### Monitoring & Alerting Architecture
- **Drift Engine:** Evidently AI `0.7.23` (`DataDriftPreset(method="psi")`, `ValueDrift(column="prediction_proba", method="psi")`, and `MissingValueCount(column="enps_score")`) in [`src/04_drift_monitoring.py`](../src/04_drift_monitoring.py). When `raw_T0_train.parquet` lacks `prediction_proba`, `04_drift_monitoring.py` automatically scores the Feast-aligned `T0` reference via `models:/corptech_employee_churn@champion` so prediction PSI is always evaluated consistently.
- **Metric Sinks:**
  - **Prometheus Pushgateway (`job="corptech_churn_drift"`, `grouping_key={"batch": batch_name}`)** scraped every `5s` by Prometheus (`honor_labels: true`), feeding the Grafana dashboard **CorpTech Churn MLOps — Drift & Data Quality Monitor**.
  - **PostgreSQL (`mlops_monitoring.drift_runs`)** storing immutable per-batch audit history (`evaluated_at`, `batch_name`, `model_name`, `model_version`, `dataset_drift_detected`, `drifted_features_share`, `max_feature_psi`, `prediction_drift_score`, `enps_missing_ratio`, `daily_hours_mean`, `mean_predicted_prob`, `report_path`).
- **Alerting Thresholds:**
  - **Dataset Drift Detected (`critical`):** Fires when `max(mlops_dataset_drift_detected) > 0`. Dataset drift is flagged if `drifted_features_share >= 0.30`, `prediction_proba` PSI `>= 0.20`, or any non-calendar behavioral/HR/survey feature exhibits severe covariate shift (`PSI >= 0.25`). Calendar-aging columns (`tenure_years`, `months_since_promotion`) remain visible in Prometheus but do not trigger false alarms during normal monthly progression (`T0 -> T1`).
  - **Upstream eNPS Missing Values Spike (`warning`):** Fires when `max(mlops_missing_value_ratio{feature="enps_score"}) > 0.05` (`> 5%` NULLs).

### Observed End-to-End Batch Comparison (`T0` Reference vs. Scored `T1_normal` & `T2_drift`)

*(Verified end-to-end on the real 200-day R2 dataset using `models:/corptech_employee_churn@champion` v4 (`LogisticRegression_Contender`): `T0` = `211,051` rows, `T1` = `20,781` rows, `T2` = `20,781` rows.)*

| Batch | Dataset Drift Detected | Drifted Features Share | `daily_hours` PSI | Prediction Drift PSI | `enps_score` Missing Ratio | Mean `daily_hours` | Mean Predicted Churn Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T1_normal` | `False` (`STABLE`) | `0.1250` (`12.50%`) | `0.0043` | `0.0070` | `0.000` (`0.0%`) | `5.28` | `0.0190` |
| `T2_drift` | `True` (`DRIFT ALERT`) | `0.1875` (`18.75%`) | `4.4115` | `0.0659` | `0.150` (`15.0%`, `3,117` NULLs) | `7.40` (`1.40x`) | `0.0332` |

### Root-Cause Diagnosis & Remediation Plan
1. **Why `03_batch_inference.py` succeeds silently on `T2_drift`:** The `@champion` sklearn pipeline includes `SimpleImputer(strategy="median")` on numeric columns and accepts out-of-distribution `daily_hours` magnitudes (`+40%`). Batch scoring therefore exits `0` with `0` NaN predictions (`20,781` scored rows), while silently inflating predicted churn (`mean_proba`: `0.0190 -> 0.0332`, `positive_rate`: `1.71% -> 4.74%`, `prediction_proba` PSI = `0.0659` vs `0.0070` on `T1_normal`).
2. **Root Causes Identified on `T2_drift`:**
   - **Severe Covariate Shift (`daily_hours` PSI = `4.4115`, mean `5.28 -> 7.40`, `+40%`):** Indicates either an operational overtime surge or an upstream timesheet unit/aggregation bug (e.g. duplicate entries not deduplicated before feature build).
   - **Upstream Data-Quality Regression (`enps_score` `15.0%` / `3,117` NULLs vs. `0.0%` baseline):** Indicates a broken pulse-survey ingestion or join pipeline dropping eNPS records.
3. **Recommended Remediation Steps:**
   - **Do NOT immediately retrain on `T2_drift`:** Retraining on corrupted `enps_score` NULLs or buggy timesheet hours would bake upstream data defects into the production model.
   - **Add an upstream Data Quality (DQ) gate** before batch inference to quarantine batches with `enps_score` NULL ratio `> 5%` or `daily_hours` PSI `> 0.25` and alert Data Engineering.
   - **Triage upstream pipelines first:** Verify timesheet deduplication and survey ETL ingestion; only schedule retraining (and evaluate a new `@champion` via Milestone 2) once upstream data integrity is restored and any genuine shift is confirmed.

### Grafana Dashboard Screenshots

- **Drift & Data Quality Monitor (`T1_normal` = `STABLE` vs. `T2_drift` = `DRIFT ALERT` & `15%` `enps_score` NULLs):**

  ![Grafana Drift & Data Quality Dashboard](images/grafana_drift_dashboard.png)

- **Grafana Alert Rules (`Dataset Drift Detected` & `Upstream eNPS Missing Values Spike` — `2 firing`):**

  ![Grafana Alert Rules Firing](images/grafana_alert_rules_firing.png)
