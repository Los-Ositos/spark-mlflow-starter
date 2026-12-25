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

[`notebooks/sandbox.ipynb`](../notebooks/sandbox.ipynb) compares Logistic Regression and LightGBM. [`src/02_train_model.py`](../src/02_train_model.py) also evaluates a calibrated LightGBM and a regularized, class-weighted Logistic Regression contender. The default chronological split over `211,051` Feast-joined rows uses a May 15 validation cutoff and a 30-day label embargo.

- **Training (`event_timestamp < 2026-04-15`)** contains `123,943` rows and `1,509` positive rows.
- **Validation (`event_timestamp >= 2026-05-15`)** contains `52,617` rows and `1,016` positive rows across `50` employees.
- **Label embargo** excludes the `34,491` rows from April 15 through May 14. Their 30-day labels can reach the validation period. `--embargo-days` controls the training split.
- **Preprocessing & Imputation:** `ColumnTransformer` with `SimpleImputer(strategy="median")` + `StandardScaler()` for numeric features and `OneHotEncoder(handle_unknown="ignore")` for categorical features, wrapped with `FixedThresholdClassifier(threshold=2000/15000)` (a fixed score cutoff of `0.1333` derived from the course costs).

The label embargo protects the start of validation. The landing data ends July 19, so the final 12,177 rows (June 20 to June 30) have fewer than 30 days of follow-up. We observed 220 positive labels there. The other 11,957 rows could still have departures beyond July 19. The simulated T2 batch adds no observed departures.

We keep the assigned May 15 to June 30 window for promotion. We also evaluate the same fitted models and predictions on the 40,440 rows through June 19. These rows have a complete 30-day observation window and 796 positives. Training reads the T1 end from the landing manifest and logs this comparison separately in MLflow. The shorter window permits fewer contacts, so compare the model rankings and contact counts alongside the simulated totals.

The outreach simulation starts with no prior contacts. It processes alerts in timestamp order per employee and accepts a new contact once 30 days have elapsed since the last contact. Each accepted alert uses its own `churned_within_30d` label. `business_profit_eur` credits €13,000 for each true-positive contact and deducts €2,000 for each false-positive contact. MLflow logs `outreach_tp`, `outreach_fp`, and `outreach_cooldown_days` alongside the daily ROC-AUC and F1. `employee_day_profit_eur` records the historical daily calculation for comparison.

The champion gate scores the registered incumbent on the same validation rows as the challengers and applies the same outreach policy. The best challenger replaces it only on a strict improvement in outreach profit. When `@champion` is absent, training registers the best candidate and assigns the alias.

We evaluated all four fitted candidates twice in the local R2 replay. Counts are true-positive and false-positive contacts after the cooldown. The regularized Logistic Regression contender led both candidate comparisons.

| Candidate | Full validation (52,617 rows) | Complete follow-up (40,440 rows) |
| :--- | ---: | ---: |
| Logistic Regression | EUR 12,000 (4 TP, 20 FP) | EUR 12,000 (4 TP, 20 FP) |
| LightGBM | EUR -18,000 (0 TP, 9 FP) | EUR -18,000 (0 TP, 9 FP) |
| Calibrated LightGBM | EUR -11,000 (1 TP, 12 FP) | EUR -9,000 (1 TP, 11 FP) |
| **Logistic Regression contender** | **EUR 48,000 (10 TP, 41 FP)** | **EUR 50,000 (10 TP, 40 FP)** |

The shorter evaluation excludes one apparent false-positive contact for the leading candidate. Its ten true-positive contacts remain eligible. The EUR 2,000 difference reflects the shorter evaluation period. The eventual outcome for the excluded contact is unknown.

### Retention economics and pilot design

The regularized Logistic Regression contender generated 51 eligible contacts. The course formula gives **€48,000** from 10 true positives and 41 false positives. Equivalently, 51 interventions cost €102,000 and preventing all ten recorded departures avoids €150,000 in replacement costs. A correct churn prediction alone cannot establish that outreach would have changed the outcome.

The number of prevented departures needed to cover the cost is €102,000 / €15,000 = 6.8, or **seven departures**. If outreach prevents five, the shortfall is €27,000. These scenarios use the [assignment's cost assumptions](STUDENT_ASSIGNMENT.md).

For a pilot, HR should randomly assign eligible employees to receive a retention offer or usual support and keep each employee in the same group throughout the study. Apply the 30-day cooldown and wait for complete follow-up. Compare departure rates between groups, estimate how many departures the offers prevented, and subtract the cost of all offers made. Expand only if the measured benefit covers costs and the sample is large enough to support that conclusion.

### Registry history and promotion

**Pilot candidate.** Regularized Logistic Regression led the four newly trained candidates under the same chronological split and 30-day label embargo. Its outreach profit ranked first in both evaluation windows.

**Local replay.** The gate retained LightGBM v1. It scored €172,000 on the full validation window under the same outreach rules. Its original training run lacks the metadata needed to verify the embargo, so that figure cannot establish a fair training comparison. Before using it for an HR decision, verify its training dates or retrain its configuration with the same embargo.

**Archived demo.** A separate registry promoted the regularized Logistic Regression contender to v6. The table and Grafana screenshots below document that deployment. Both deployments load the model through the same registry alias. The version number depends on the registry's history.

| Model | Temporal Split Cutoff (30d Embargo) | Validation ROC-AUC | Validation F1 | Employee-Day Profit (EUR) | 30d Outreach Profit (EUR) | Promoted to `@champion`? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `2026-05-15` | `0.8529` | `0.1348` | `639,000` | `12,000` (`TP=4, FP=20`) | No |
| LightGBM (Uncalibrated Baseline) | `2026-05-15` | `0.7814` | `0.0034` | `-264,000` | `-18,000` (`TP=0, FP=9`) | No |
| LightGBM_Calibrated (`max_depth=2`, `cv=3`) | `2026-05-15` | `0.8072` | `0.0815` | `293,000` | `-11,000` (`TP=1, FP=12`) | No |
| **LogisticRegression_Contender (`C=0.05`, `w=1.5`)** | `2026-05-15` | **`0.8529`** | **`0.1931`** | **`1,043,000`** | **`48,000` (`TP=10, FP=41`)** | **Yes (`v6`)** |

---

## 4. Drift Monitoring, Alert Thresholds & Incident Diagnosis (Milestones 3–4)

Batch inference reads only the five history columns needed to reproduce the Spark row windows. T1 uses T0. T2 uses both T0 and T1, with the most recent 29 observations per employee strictly before the batch start. The July 20 to July 31 gap adds no rows. Identical history rows count once, conflicting employee/timestamp keys fail, and the output contains only target rows in their original order.

### Monitoring & Alerting Architecture
- **Drift Engine:** Evidently AI `0.7.23` (`DataDriftPreset(method="psi")`, `ValueDrift(column="prediction_proba", method="psi")`, and `MissingValueCount(column="enps_score")`) in [`src/04_drift_monitoring.py`](../src/04_drift_monitoring.py). When `raw_T0_train.parquet` lacks `prediction_proba`, `04_drift_monitoring.py` automatically scores the Feast-aligned `T0` reference via `models:/corptech_employee_churn@champion` so prediction PSI is always evaluated consistently.
- **Metric Sinks:**
  - **Prometheus Pushgateway (`job="corptech_churn_drift"`, `grouping_key={"batch": batch_name}`)** scraped every `5s` by Prometheus (`honor_labels: true`), feeding the Grafana dashboard **CorpTech Churn MLOps — Drift & Data Quality Monitor**.
  - **PostgreSQL (`mlops_monitoring.drift_runs`)** storing immutable per-batch audit history (`evaluated_at`, `batch_name`, `model_name`, `model_version`, `dataset_drift_detected`, `drifted_features_share`, `max_feature_psi`, `prediction_drift_score`, `enps_missing_ratio`, `daily_hours_mean`, `mean_predicted_prob`, `report_path`).
- **Alerting Thresholds:**
  - **Dataset Drift Detected (`critical`):** Fires when `max(mlops_dataset_drift_detected) > 0`. Dataset drift is flagged if `drifted_features_share >= 0.30`, `prediction_proba` PSI `>= 0.20`, or any non-calendar behavioral/HR/survey feature exhibits severe covariate shift (`PSI >= 0.25`). Calendar-aging columns (`tenure_years`, `months_since_promotion`) remain visible in Prometheus but do not trigger false alarms during normal monthly progression (`T0 -> T1`).
  - **Upstream eNPS Missing Values Spike (`warning`):** Fires when `max(mlops_missing_value_ratio{feature="enps_score"}) > 0.05` (`> 5%` NULLs).

### Observed End-to-End Batch Comparison (`T0` Reference vs. Scored `T1_normal` & `T2_drift`)

*(Archived v6 run and Grafana screenshots, verified on the real 200-day R2 dataset using `models:/corptech_employee_churn@champion` v6 (`LogisticRegression_Contender`) and T1-only history for T2: `T0` = `211,051` rows, `T1` = `20,781` rows, `T2` = `20,781` rows.)*

| Batch | Dataset Drift Detected | Drifted Features Share | `daily_hours` PSI | Prediction Drift PSI | `enps_score` Missing Ratio | Mean `daily_hours` | Mean Predicted Churn Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T1_normal` | `False` (`STABLE`) | `0.1250` (`12.50%`) | `0.0043` | `0.0049` | `0.000` (`0.0%`) | `5.28` | `0.0152` |
| `T2_drift` | `True` (`DRIFT ALERT`) | `0.1875` (`18.75%`) | `4.4115` | `0.0036` | `0.150` (`15.0%`, `3,117` NULLs) | `7.40` (`1.40x`) | `0.0182` |

### Local replay with both history files

The local gate retained LightGBM v1 for this replay. The first August snapshot had 29 earlier observations for all 1,099 employees. For all 20,781 T2 rows, the scored hours average, billable ratio average and weekend work count matched an independent rolling calculation over T0, T1 and T2.

| Batch | Flagged employee-days | Distinct employees flagged | Prediction PSI | Raw features drifting | eNPS missing | Grafana rules firing |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 alone | 52 | 5 | 0.0328 | 2/16 | 0% | 0 |
| T2 after T1 | 105 | 16 | 0.0632 | 3/16 | 15% | 2 |

The T1 and T2 scores use the same registered version. Both prediction PSI values are below 0.20. The T2 daily-hours PSI of 4.4115 crosses the severe feature threshold of 0.25. The missing eNPS share crosses its independent 5% threshold. Grafana recorded both rules moving from normal to firing.

### Root-Cause Diagnosis & Remediation Plan

The seeder deliberately multiplies T2 hours by 1.4 and removes 15% of eNPS responses. The incident hypotheses below describe how these two injected faults could arise in a real upstream feed. The positive rate counts employee-days, so one employee can contribute several flagged rows.

1. **Why the archived v6 run completed on `T2_drift`:** The `@champion` sklearn pipeline includes `SimpleImputer(strategy="median")` on numeric columns and accepts out-of-distribution `daily_hours` magnitudes (`+40%`). Batch scoring therefore exits `0` with `0` NaN predictions (`20,781` scored rows), while silently inflating predicted churn (`mean_proba`: `0.0152 -> 0.0182`, `positive_rate`: `1.07% -> 1.55%`, `+45%` flagged employee-days).
2. **Root Causes Identified on `T2_drift`:**
   - **Severe Covariate Shift (`daily_hours` PSI = `4.4115`, mean `5.28 -> 7.40`, `+40%`):** Indicates either an operational overtime surge or an upstream timesheet unit/aggregation bug (e.g. duplicate entries not deduplicated before feature build).
   - **Upstream Data-Quality Regression (`enps_score` `15.0%` / `3,117` NULLs vs. `0.0%` baseline):** Indicates a broken pulse-survey ingestion or join pipeline dropping eNPS records.
3. **Business response to T2**
   - **HR Operations** holds the affected outreach list. Both alerts fired even though scoring completed and prediction PSI stayed below 0.20.
   - **Data Engineering** checks timesheet units, duplicate entries and survey joins against the source. If the hours increase reflects genuine overtime, HR and the model owner should review the changed working conditions before considering retraining.
   - **The MLOps operator** rescores corrected inputs with the recorded model version, reruns monitoring and checks the audit row. HR releases the list only after both rules return to normal and the data owner signs off. The [runbook](runbook.md#when-to-pause-outreach) describes this manual decision.

### Grafana Dashboard Screenshots

- **`T1_normal` Alone — Drift & Data Quality Monitor (`T1_normal` = `STABLE`, `0%` `enps_score` missing, `v6`):**

  ![Grafana T1 Normal Dashboard](images/grafana_t1_normal_dashboard.png)

- **`T1_normal` Alone — Grafana Alert Rules (`2 normal`, `0 firing`):**

  ![Grafana T1 Alert Rules Normal](images/grafana_t1_alerts_normal.png)

- **After `T2_drift` — Drift & Data Quality Monitor (`T1_normal` = `STABLE` vs. `T2_drift` = `DRIFT ALERT` & `15.0%` `enps_score` NULLs, `v6`):**

  ![Grafana Drift & Data Quality Dashboard](images/grafana_drift_dashboard.png)

- **After `T2_drift` — Grafana Alert Rules (`Dataset Drift Detected` & `Upstream eNPS Missing Values Spike` — `2 firing`):**

  ![Grafana Alert Rules Firing](images/grafana_alert_rules_firing.png)
