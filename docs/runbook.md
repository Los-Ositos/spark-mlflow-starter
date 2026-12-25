# Operations Runbook

Use this guide to start the local stack, reproduce the model comparison, and verify drift alerts before releasing a batch to HR.

---

## 1. Prerequisites & First Boot

- **Required:** Docker Desktop (with Docker Compose v2)
- **Optional (local linting / tests without Docker):** [`uv`](https://docs.astral.sh/uv/)

1. Create `.env` from the example template:
   ```bash
   cp .env.example .env
   ```
2. Build and start all services:
   ```bash
   make up
   # Windows PowerShell:
   .\scripts\run.ps1 -Task up
   ```
3. Verify all containers are running / healthy (`minio-init` should exit `0`):
   ```bash
   docker compose ps
   ```

---

## 2. Downloading & Seeding Datasets (`T0`, `T1`, `T2`)

### Primary: Cloudflare R2 Landing Dataset (same bucket as `spark-lakehouse-starter`)
1. Populate `R2_ACCOUNT_ID`, `R2_BUCKET_NAME`, `R2_PREFIX=course-2026/archives`, `R2_STUDENT_ACCESS_KEY_ID`, and `R2_STUDENT_SECRET_ACCESS_KEY` in `.env` (or pass `--url` / set `DATASET_DOWNLOAD_URL`).
2. Download & verify checksums into `./data/landing`:
   ```bash
   ./scripts/download_data.sh
   # Windows PowerShell: .\scripts\download_data.ps1
   # Verify existing files only: ./scripts/download_data.sh --verify-only
   ```
3. Build `data/raw_T0_train.parquet`, `data/raw_T1_prod_normal.parquet`, and `data/raw_T2_prod_drift.parquet` (auto-downloads from R2 if `./data/landing` is empty and `.env` is configured):
   ```bash
   make seed-data
   # PowerShell: .\scripts\run.ps1 -Task seed-data
   ```

### Optional Fallbacks: Custom Landing Path or Offline Synthetic Demo
```bash
# Convert an already-downloaded landing directory from another path:
uv run python scripts/seed_data.py --from-landing ../spark-lakehouse-starter/data/landing

# Offline synthetic dataset when Cloudflare R2 credentials are not set:
make seed-data-synthetic
# PowerShell: .\scripts\run.ps1 -Task seed-data-synthetic
```

---

## 3. Running Milestones 1–4

```bash
# Milestone 1: Compute PySpark features & materialize Feast (MinIO + Redis)
make build-features

# Milestone 2: Train & register @champion model in MLflow
make train

# Milestone 3: Score T1_normal and T2_drift via models:/corptech_employee_churn@champion
make infer

# Milestone 4: Run Evidently AI drift checks -> Prometheus Pushgateway & Postgres
make monitor
```

*(On Windows without GNU `make`, substitute `.\scripts\run.ps1 -Task <task>`.)*

After training, check `business_profit_eur` in MLflow for the simulated 30-day outreach policy. `employee_day_profit_eur` shows the daily comparison. When a champion exists, training rescores it on the current validation set.

For the real 200-day dataset, compare the primary outreach profit with `fully_observed_business_profit_eur` in the same run. Training reads the observed T1 end from the adjacent `data/seed_manifest.json`. Keep that file with its T0 Parquet. Synthetic data and standalone files without a matching landing manifest skip the secondary check.

Model version numbers depend on the local MLflow registry. Note the champion version and model family after the gate runs, then verify both prediction files and both Postgres records use that version. A high-scoring older incumbent can remain champion even when the new comparison is complete. Check `train_last_day` and `outreach_cooldown_days` on the runs before comparing historical profits.

Both inference runners pass T0 as history for T1. For T2 they repeat `--history` with T0 and T1 so the 30-row window spans both files. Use the same raw inputs that produced the training features.

For a staged Grafana demo, start with a clean demo Pushgateway. Run the T1 command and wait for both rules to show normal. Then run the T2 command and verify both rules fire. Allow at least 15 seconds for each scrape and evaluation. The rules use the maximum across batch groups, so a retained T2 sample can keep alerts firing during a T1 replay.

```bash
docker compose exec -T spark-jupyter python src/04_drift_monitoring.py --reference data/raw_T0_train.parquet --current data/predictions_T1_normal.parquet --batch-name T1_normal
docker compose exec -T spark-jupyter python src/04_drift_monitoring.py --reference data/raw_T0_train.parquet --current data/predictions_T2_drift.parquet --batch-name T2_drift
```
### When to pause outreach

This is a manual release decision. The pipeline can still write predictions and reports for a batch that fails the quality checks.

| Batch condition | Owner and action |
| :--- | :--- |
| T1 is stable and both rules are normal | HR Operations may review the list for the approved pilot and apply the 30-day contact limit. |
| Either rule fires, a rule has no data, or the latest batch is missing | HR Operations holds the list. The MLOps operator records the batch, model version and report path and alerts Data Engineering. |
| Data Engineering has corrected the feed | The operator rescores the affected batch with the same model version and republishes monitoring under the same batch name. Check the latest Postgres record, the dashboard and both alert rules. |
| Both rules are normal and the data owner has verified the corrected batch | HR Operations can release the corrected list. If the shift reflects a real change in working patterns, keep outreach paused until HR and the model owner assess the change. |

In the T2 exercise, daily hours rose 40% and 15% of eNPS responses went missing. Check timesheet units, duplicate entries and survey joins first. [See the measured shifts and diagnosis](architecture.md#root-cause-diagnosis--remediation-plan).


---

## 4. Service Endpoints & Default Credentials

| Service | URL | Default Credentials |
| :--- | :--- | :--- |
| JupyterLab | `http://localhost:8888` | Token disabled (local dev) |
| Spark UI *(active job)* | `http://localhost:4040` | — |
| MLflow UI | `http://localhost:5000` | — |
| MinIO Console | `http://localhost:9001` | `minioadmin` / `minioadmin` |
| Prometheus | `http://localhost:9090` | — |
| Pushgateway | `http://localhost:9091` | — |
| Grafana | `http://localhost:3000` | `admin` / `admin` |

---

## 5. Verification & Troubleshooting

See [**`docs/SANITY_CHECKS.md`**](./SANITY_CHECKS.md) for expected row counts, class balance numbers, Feast/MLflow verification steps, and Grafana drift benchmarks across `T0`, `T1`, and `T2`.

```bash
# Run unit tests
make test

# Run Ruff lint & format checks
make lint

# Inspect Grafana or MLflow logs
docker compose logs -f grafana mlflow
```

### Troubleshooting Notes (Observed During Local Setup)

- **macOS Port `5000` Conflict (`MLflow` vs. AirPlay Receiver):** On macOS, `ControlCenter` (AirPlay Receiver) often binds port `5000`, causing `make up` to fail with `bind: address already in use` or returning HTTP `403`. Either disable AirPlay Receiver in macOS System Settings or set `MLFLOW_PORT=5001` in `.env` (with `localhost:5001,127.0.0.1:5001` allowed in `MLFLOW_SERVER_ALLOWED_HOSTS` in `docker-compose.yml`). Inside the Docker network, `spark-jupyter` still reaches MLflow at `http://mlflow:5000`.
- **Port Conflicts (`POSTGRES_PORT`):** If a local PostgreSQL instance already binds host port `5432`, set `POSTGRES_PORT=5433` in `.env`. Containers inside `mlops-net` (`spark-jupyter`, `mlflow`, `grafana`) still connect to `postgres:5432` internally; host-side CLI commands should use `localhost:5433`.
- **Cloudflare R2 Credentials Hygiene:** Keep `R2_ACCOUNT_ID`, `R2_BUCKET_NAME`, `R2_STUDENT_ACCESS_KEY_ID`, and `R2_STUDENT_SECRET_ACCESS_KEY` strictly in local `.env` (gitignored) and never commit populated values to `.env.example` (otherwise CI `gitleaks` and `test_r2_download_configuration_and_scripts` fail).
- **Grafana Alerts & Prometheus Scrape Cadence:** Prometheus scrapes Pushgateway every `5s` (`infra/prometheus/prometheus.yml`) and Grafana evaluates provisioned alert rules every `10s` (`infra/grafana/provisioning/alerting/drift_alerts.yml`). Wait ~15 seconds after `make monitor` before refreshing `http://localhost:3000/alerting/list` or checking raw Pushgateway metrics:
  ```bash
  curl -fsS http://localhost:9091/metrics | grep mlops_
  ```
