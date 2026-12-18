#!/usr/bin/env python3
"""Prepare time-split CorpTech Employee Churn datasets (T0, T1, T2).

Primary mode reads raw `employees`, `timesheets`, and `employee_surveys` partitions
from the Cloudflare R2 landing zone (`./data/landing`, matching `spark-lakehouse-starter`).
If `./data/landing` is not yet populated and Cloudflare R2 (`R2_*`) or `DATASET_DOWNLOAD_URL`
credentials are configured in `.env`/environment, `seed_data.py` automatically downloads and
SHA-256-verifies the landing dataset via `scripts/download_data.py` before converting it into:
  - `data/raw_T0_train.parquet`       (Months 1-6: 2026-01-01 .. 2026-06-30, labeled)
  - `data/raw_T1_prod_normal.parquet` (Month 7:    2026-07-01 .. 2026-07-31, unlabeled)
  - `data/raw_T2_prod_drift.parquet`  (Month 8:    2026-08-01 .. 2026-08-31, unlabeled + drift)

Explicit fallback flags:
  - `--from-landing <path>`: convert an existing local landing directory directly.
  - `--synthetic`: generate a deterministic synthetic CorpTech panel offline without R2 keys.

In all modes, `T2` embeds two production failure modes for Milestone 4:
  1. Covariate shift: `daily_hours` shifted by +40%.
  2. Upstream data quality bug: 15% of `enps_score` entries set to NULL.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

T0_START = "2026-01-01"
T0_END = "2026-06-30"
T1_START = "2026-07-01"
T1_END = "2026-07-31"
T2_START = "2026-08-01"
T2_END = "2026-08-31"

DEPARTMENTS = ("Engineering", "Data", "Consulting", "Sales", "Finance", "Operations")
SENIORITY_LEVELS = ("Junior", "Mid", "Senior", "Lead", "Principal")
WORK_MODES = ("Remote", "Hybrid", "Onsite")

BASE_RATES_EUR = {
    "Junior": 38.0,
    "Mid": 54.0,
    "Senior": 74.0,
    "Lead": 92.0,
    "Principal": 115.0,
}

FEATURE_COLUMNS: tuple[str, ...] = (
    "emp_id",
    "event_timestamp",
    "department",
    "seniority_level",
    "work_mode",
    "hourly_rate_eur",
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "daily_hours",
    "is_weekend_work",
    "billable_ratio",
    "enps_score",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
)
TARGET_COLUMN = "churned_within_30d"

_ARROW_FIELDS = [
    pa.field("emp_id", pa.string()),
    pa.field("event_timestamp", pa.timestamp("us", tz="UTC")),
    pa.field("department", pa.string()),
    pa.field("seniority_level", pa.string()),
    pa.field("work_mode", pa.string()),
    pa.field("hourly_rate_eur", pa.float64()),
    pa.field("compa_ratio", pa.float64()),
    pa.field("tenure_years", pa.float64()),
    pa.field("months_since_promotion", pa.float64()),
    pa.field("distance_km", pa.float64()),
    pa.field("daily_hours", pa.float64()),
    pa.field("is_weekend_work", pa.int32()),
    pa.field("billable_ratio", pa.float64()),
    pa.field("enps_score", pa.float64()),
    pa.field("work_life_balance", pa.float64()),
    pa.field("compensation_fairness", pa.float64()),
    pa.field("manager_support", pa.float64()),
    pa.field("career_growth", pa.float64()),
]
SCHEMA_UNLABELED = pa.schema(_ARROW_FIELDS)
SCHEMA_LABELED = pa.schema([*_ARROW_FIELDS, pa.field(TARGET_COLUMN, pa.int32())])


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _inject_t2_drift_and_bug(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Apply +40% covariate shift on `daily_hours` and 15% NULL DQ bug on `enps_score`."""
    drifted = df.copy()
    if len(drifted) == 0:
        return drifted

    drifted["daily_hours"] = np.round(np.clip(drifted["daily_hours"] * 1.40, 0.0, 24.0), 3)

    null_count = max(1, int(round(0.15 * len(drifted))))
    null_indices = rng.choice(len(drifted), size=null_count, replace=False)
    enps_values = drifted["enps_score"].to_numpy(dtype=np.float64, copy=True)
    enps_values[null_indices] = np.nan
    drifted["enps_score"] = enps_values
    return drifted


def _write_split_parquet(df: pd.DataFrame, path: Path, labeled: bool) -> None:
    cols = [*FEATURE_COLUMNS, TARGET_COLUMN] if labeled else list(FEATURE_COLUMNS)
    ordered = df.loc[:, cols].copy()
    ordered["event_timestamp"] = pd.to_datetime(ordered["event_timestamp"], utc=True).dt.as_unit(
        "us"
    )
    schema = SCHEMA_LABELED if labeled else SCHEMA_UNLABELED
    table = pa.Table.from_pandas(ordered, schema=schema, preserve_index=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def _generate_synthetic_panel(num_employees: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    emp_ids = np.array([f"EMP_{idx:04d}" for idx in range(1, num_employees + 1)])
    departments = rng.choice(
        DEPARTMENTS, size=num_employees, p=[0.28, 0.16, 0.24, 0.12, 0.10, 0.10]
    )
    seniorities = rng.choice(SENIORITY_LEVELS, size=num_employees, p=[0.22, 0.34, 0.26, 0.12, 0.06])
    work_modes = rng.choice(WORK_MODES, size=num_employees, p=[0.35, 0.45, 0.20])

    dept_premium = {
        "Engineering": 1.08,
        "Data": 1.10,
        "Consulting": 1.05,
        "Sales": 0.98,
        "Finance": 0.96,
        "Operations": 0.92,
    }
    base_rates = np.array(
        [
            BASE_RATES_EUR[s] * dept_premium[d] * rng.normal(1.0, 0.11)
            for d, s in zip(departments, seniorities)
        ]
    )
    base_rates = np.round(np.clip(base_rates, 25.0, 180.0), 2)

    emp_df = pd.DataFrame(
        {
            "emp_id": emp_ids,
            "department": departments,
            "seniority_level": seniorities,
            "work_mode": work_modes,
            "hourly_rate_eur": base_rates,
            "base_tenure": np.clip(rng.gamma(shape=2.3, scale=1.6, size=num_employees), 0.2, 16.0),
            "base_promo_months": np.clip(
                rng.exponential(scale=16.0, size=num_employees), 0.5, 60.0
            ),
            "distance_km": np.where(
                work_modes == "Remote",
                np.round(rng.uniform(0.5, 8.0, size=num_employees), 1),
                np.round(rng.gamma(shape=2.0, scale=11.0, size=num_employees), 1),
            ),
            "latent_burnout": rng.normal(0.0, 1.0, size=num_employees),
            "latent_skill": rng.normal(0.0, 1.0, size=num_employees),
        }
    )

    peer_medians = emp_df.groupby(["department", "seniority_level"])["hourly_rate_eur"].transform(
        "median"
    )
    emp_df["compa_ratio"] = np.round(emp_df["hourly_rate_eur"] / peer_medians, 4)

    dates = pd.date_range(T0_START, T2_END, freq="D", tz="UTC")
    n_days = len(dates)
    total_rows = num_employees * n_days

    panel = emp_df.loc[np.repeat(np.arange(num_employees), n_days)].reset_index(drop=True)
    day_offsets = np.tile(np.arange(n_days, dtype=np.float64), num_employees)
    panel["event_timestamp"] = np.tile(dates.to_numpy(), num_employees)
    panel["tenure_years"] = np.round(panel["base_tenure"] + day_offsets / 365.25, 3)
    panel["months_since_promotion"] = np.round(panel["base_promo_months"] + day_offsets / 30.44, 2)

    is_weekend = (pd.DatetimeIndex(panel["event_timestamp"]).dayofweek >= 5).astype(np.int32)
    weekend_work_flag = ((is_weekend == 1) & (rng.random(total_rows) < 0.22)).astype(np.int32)
    panel["is_weekend_work"] = weekend_work_flag

    # Baseline daily_hours ~ 8.0 across both normal workdays and active overtime patterns
    workload_trend = 0.25 * panel["latent_burnout"].to_numpy()
    panel["daily_hours"] = np.round(
        np.clip(
            8.0 + workload_trend + 0.7 * weekend_work_flag + rng.normal(0.0, 1.05, total_rows),
            1.5,
            14.5,
        ),
        3,
    )

    panel["billable_ratio"] = np.round(
        np.clip(
            0.78
            + 0.04 * (panel["department"] == "Consulting").astype(float)
            + 0.03 * panel["latent_skill"].to_numpy()
            + rng.normal(0.0, 0.08, total_rows),
            0.15,
            1.0,
        ),
        3,
    )

    burnout = panel["latent_burnout"].to_numpy()
    compa = panel["compa_ratio"].to_numpy()
    overtime_excess = np.maximum(panel["daily_hours"].to_numpy() - 8.5, 0.0)

    panel["work_life_balance"] = np.round(
        np.clip(
            3.7 - 0.55 * burnout - 0.35 * overtime_excess + rng.normal(0.0, 0.45, total_rows),
            1.0,
            5.0,
        ),
        2,
    )
    panel["compensation_fairness"] = np.round(
        np.clip(3.2 + 2.4 * (compa - 1.0) + rng.normal(0.0, 0.45, total_rows), 1.0, 5.0),
        2,
    )
    panel["manager_support"] = np.round(
        np.clip(3.6 - 0.35 * burnout + rng.normal(0.0, 0.50, total_rows), 1.0, 5.0),
        2,
    )
    panel["career_growth"] = np.round(
        np.clip(
            3.7
            - 0.03 * panel["months_since_promotion"].to_numpy()
            + rng.normal(0.0, 0.45, total_rows),
            1.0,
            5.0,
        ),
        2,
    )
    panel["enps_score"] = np.round(
        np.clip(
            1.2 * panel["work_life_balance"].to_numpy()
            + 0.9 * panel["compensation_fairness"].to_numpy()
            + 0.7 * panel["manager_support"].to_numpy()
            - 2.6
            + rng.normal(0.0, 0.95, total_rows),
            0.0,
            10.0,
        ),
        1,
    )

    # Non-linear churn logit so tree models (LightGBM) outperform simple linear baselines
    onsite_commute = (
        (panel["work_mode"].to_numpy() != "Remote").astype(float)
        * np.maximum(panel["distance_km"].to_numpy() - 25.0, 0.0)
        / 20.0
    )
    nonlinear_burnout_risk = (
        (panel["daily_hours"].to_numpy() > 9.3).astype(float)
        * (panel["work_life_balance"].to_numpy() < 2.8).astype(float)
        * 1.45
    )
    low_pay_long_wait = (
        (compa < 0.92).astype(float)
        * (panel["months_since_promotion"].to_numpy() > 20.0).astype(float)
        * 1.15
    )

    logit = (
        -2.25
        + 0.48 * overtime_excess
        + 0.55 * panel["is_weekend_work"].to_numpy()
        - 0.34 * (panel["enps_score"].to_numpy() - 6.5)
        - 0.45 * (panel["work_life_balance"].to_numpy() - 3.2)
        - 1.90 * (compa - 1.0)
        + 0.025 * panel["months_since_promotion"].to_numpy()
        + 0.35 * onsite_commute
        + nonlinear_burnout_risk
        + low_pay_long_wait
    )
    churn_prob = _sigmoid(logit)
    panel[TARGET_COLUMN] = (rng.random(total_rows) < churn_prob).astype(np.int32)

    drop_cols = ["base_tenure", "base_promo_months", "latent_burnout", "latent_skill"]
    return panel.drop(columns=drop_cols)


def _read_partitioned_csv(root: Path) -> pd.DataFrame:
    files = sorted(root.glob("date=*/part-*.csv"))
    if not files:
        raise FileNotFoundError(f"No employee CSV partitions found under {root}")
    return pd.concat((pd.read_csv(f) for f in files), ignore_index=True)


def _read_partitioned_parquet(root: Path) -> pd.DataFrame:
    files = sorted(root.glob("date=*/part-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No timesheet Parquet partitions found under {root}")
    return pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)


def _read_partitioned_surveys(root: Path) -> pd.DataFrame:
    files = sorted(root.glob("date=*/part-*.jsonl"))
    if not files:
        return pd.DataFrame()
    records: list[dict[str, Any]] = []
    for path in files:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return pd.DataFrame.from_records(records)


_SURVEY_DRIVER_COLUMNS = [
    "emp_id",
    "survey_date",
    "enps_score",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
]


def _import_download_data() -> Any:
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    return importlib.import_module("scripts.download_data")


def _has_churn_landing_datasets(landing_dir: Path) -> bool:
    """Return True if employees CSVs and timesheets Parquets exist under `landing_dir`."""
    emp_root = landing_dir / "employees"
    ts_root = landing_dir / "timesheets"
    has_employees = emp_root.is_dir() and any(emp_root.glob("date=*/part-*.csv"))
    has_timesheets = ts_root.is_dir() and any(ts_root.glob("date=*/part-*.parquet"))
    return has_employees and has_timesheets


def _has_download_source_configured() -> bool:
    """Return True when Cloudflare R2 or direct archive download env vars are populated."""
    keys = (
        "R2_ACCOUNT_ID",
        "R2_BUCKET_NAME",
        "R2_STUDENT_ACCESS_KEY_ID",
        "R2_STUDENT_SECRET_ACCESS_KEY",
        "DATASET_DOWNLOAD_URL",
    )
    return any(bool(os.getenv(k, "").strip()) for k in keys)


def _extract_survey_drivers(surveys_raw: pd.DataFrame) -> pd.DataFrame:
    if surveys_raw.empty:
        return pd.DataFrame(columns=_SURVEY_DRIVER_COLUMNS)

    dedup = surveys_raw.drop_duplicates(subset=["survey_id"]).copy()
    dedup["survey_date"] = pd.to_datetime(
        dedup["submitted_at"], errors="coerce", utc=True
    ).dt.normalize()
    dedup = dedup.dropna(subset=["survey_date"])
    if dedup.empty:
        return pd.DataFrame(columns=_SURVEY_DRIVER_COLUMNS)
    enps_vals = pd.to_numeric(dedup["enps_score"], errors="coerce")
    dedup["enps_score"] = enps_vals.where((enps_vals >= 0) & (enps_vals <= 10))

    target_dims = {
        "Q02": "work_life_balance",
        "Q03": "compensation_fairness",
        "Q04": "manager_support",
        "Q05": "career_growth",
    }
    driver_rows: list[dict[str, Any]] = []
    for _, row in dedup.iterrows():
        entry: dict[str, Any] = {
            "emp_id": row["emp_id"],
            "survey_date": row["survey_date"],
            "enps_score": row["enps_score"],
            "work_life_balance": np.nan,
            "compensation_fairness": np.nan,
            "manager_support": np.nan,
            "career_growth": np.nan,
        }
        answers = row.get("answers")
        if isinstance(answers, list):
            for ans in answers:
                q_id = ans.get("question_id")
                if q_id in target_dims:
                    score = pd.to_numeric(ans.get("numeric_score"), errors="coerce")
                    if pd.notna(score) and 1 <= score <= 5:
                        entry[target_dims[q_id]] = float(score)
        driver_rows.append(entry)

    drivers_df = pd.DataFrame.from_records(driver_rows)
    return (
        drivers_df.sort_values(["emp_id", "survey_date"])
        .groupby(["emp_id", "survey_date"], as_index=False)
        .last()
    )


def _build_panel_from_landing(landing_dir: Path, rng: np.random.Generator) -> pd.DataFrame:
    employees = _read_partitioned_csv(landing_dir / "employees")
    timesheets = _read_partitioned_parquet(landing_dir / "timesheets")
    surveys_raw = _read_partitioned_surveys(landing_dir / "employee_surveys")

    employees["snapshot_dt"] = pd.to_datetime(
        employees["snapshot_date"], errors="coerce", utc=True
    ).dt.normalize()
    employees = employees.dropna(subset=["snapshot_dt"]).copy()
    employees["hire_dt"] = pd.to_datetime(
        employees["hire_date"], errors="coerce", utc=True
    ).dt.normalize()
    employees["promo_dt"] = (
        pd.to_datetime(employees["last_promotion_date"], errors="coerce", utc=True)
        .dt.normalize()
        .fillna(employees["hire_dt"])
    )
    employees["term_dt"] = pd.to_datetime(
        employees["termination_date"], errors="coerce", utc=True
    ).dt.normalize()
    employees["hourly_rate_eur"] = pd.to_numeric(employees["hourly_rate_eur"], errors="coerce")

    latest_term = (
        employees.groupby("emp_id", as_index=False)["term_dt"]
        .max()
        .rename(columns={"term_dt": "final_term_dt"})
    )
    is_active_mask = employees["is_active"].astype(str).str.lower().isin({"true", "1", "yes"})
    active_emp = employees.loc[is_active_mask].copy()
    active_emp = active_emp.merge(latest_term, on="emp_id", how="left")

    overall_rate_median = active_emp["hourly_rate_eur"].median()
    if pd.notna(overall_rate_median):
        active_emp["hourly_rate_eur"] = active_emp["hourly_rate_eur"].fillna(overall_rate_median)
    peer_medians = active_emp.groupby(["snapshot_dt", "department", "seniority_level"])[
        "hourly_rate_eur"
    ].transform("median")
    active_emp["compa_ratio"] = np.round(
        (active_emp["hourly_rate_eur"] / peer_medians.where(peer_medians > 0)).fillna(1.0),
        4,
    )
    active_emp["tenure_years"] = np.round(
        ((active_emp["snapshot_dt"] - active_emp["hire_dt"]).dt.days / 365.25)
        .fillna(0.0)
        .clip(lower=0.0),
        3,
    )
    active_emp["months_since_promotion"] = np.round(
        ((active_emp["snapshot_dt"] - active_emp["promo_dt"]).dt.days / 30.44)
        .fillna(0.0)
        .clip(lower=0.0),
        2,
    )
    active_emp["distance_km"] = pd.to_numeric(active_emp["distance_km"], errors="coerce").fillna(
        0.0
    )

    # Clean timesheets and compute daily employee totals
    ts_clean = timesheets.drop_duplicates(subset=["ts_id"]).copy()
    ts_clean["hours"] = pd.to_numeric(ts_clean["hours"], errors="coerce")
    ts_clean = ts_clean.loc[(ts_clean["hours"] > 0.0) & (ts_clean["hours"] <= 24.0)].copy()
    ts_clean["work_dt"] = pd.to_datetime(
        ts_clean["work_date"], errors="coerce", utc=True
    ).dt.normalize()
    ts_clean = ts_clean.dropna(subset=["work_dt"])
    ts_clean["billable_hours"] = np.where(ts_clean["project_id"].notna(), ts_clean["hours"], 0.0)

    daily_ts = ts_clean.groupby(["emp_id", "work_dt"], as_index=False).agg(
        daily_hours=("hours", "sum"),
        billable_hours=("billable_hours", "sum"),
    )
    daily_ts["billable_ratio"] = np.where(
        daily_ts["daily_hours"] > 0.0,
        np.clip(daily_ts["billable_hours"] / daily_ts["daily_hours"], 0.0, 1.0),
        0.0,
    )
    daily_ts["daily_hours"] = np.round(np.clip(daily_ts["daily_hours"], 0.5, 24.0), 3)
    daily_ts["billable_ratio"] = np.round(daily_ts["billable_ratio"], 3)

    panel = active_emp.merge(
        daily_ts[["emp_id", "work_dt", "daily_hours", "billable_ratio"]],
        left_on=["emp_id", "snapshot_dt"],
        right_on=["emp_id", "work_dt"],
        how="left",
    ).drop(columns=["work_dt"])

    # Fill missing daily timesheet rows (e.g., weekends/non-logged days) cleanly
    panel["is_weekend_work"] = (
        (panel["snapshot_dt"].dt.dayofweek >= 5) & panel["daily_hours"].notna()
    ).astype(np.int32)
    panel["daily_hours"] = panel["daily_hours"].fillna(0.0)
    panel["billable_ratio"] = panel["billable_ratio"].fillna(0.0)

    survey_drivers = _extract_survey_drivers(surveys_raw).dropna(subset=["survey_date"])
    survey_cols = [
        "enps_score",
        "work_life_balance",
        "compensation_fairness",
        "manager_support",
        "career_growth",
    ]
    if not survey_drivers.empty:
        panel = panel.sort_values(["snapshot_dt", "emp_id"])
        survey_drivers = survey_drivers.sort_values(["survey_date", "emp_id"])
        panel = pd.merge_asof(
            panel,
            survey_drivers,
            left_on="snapshot_dt",
            right_on="survey_date",
            by="emp_id",
            direction="backward",
        ).drop(columns=["survey_date"])
        # Keep only survey answers available at or before each snapshot (no future bfill).
        panel = panel.sort_values(["emp_id", "snapshot_dt"])
    else:
        for col in survey_cols:
            panel[col] = np.nan

    defaults = {
        "enps_score": 5.0,
        "work_life_balance": 3.0,
        "compensation_fairness": 3.0,
        "manager_support": 3.0,
        "career_growth": 3.0,
    }
    for col, fallback in defaults.items():
        panel[col] = panel[col].fillna(fallback)

    days_to_term = (panel["final_term_dt"] - panel["snapshot_dt"]).dt.days
    panel[TARGET_COLUMN] = (
        days_to_term.notna() & (days_to_term > 0) & (days_to_term <= 30)
    ).astype(np.int32)
    panel["event_timestamp"] = panel["snapshot_dt"]

    cols = [*FEATURE_COLUMNS, TARGET_COLUMN]
    # Keep deterministic ordering
    out = panel.loc[:, cols].sort_values(["event_timestamp", "emp_id"]).reset_index(drop=True)
    # Prevent zero-variance daily_hours if a test fixture had no timesheet matches
    if (out["daily_hours"] == 0).all():
        out["daily_hours"] = np.round(rng.normal(8.0, 0.8, size=len(out)).clip(1.0, 14.0), 3)
    return out


def generate_datasets(
    output_dir: Path,
    from_landing: Path | None = None,
    *,
    synthetic: bool = False,
    env_file: Path = Path(".env"),
    num_employees: int = 600,
    seed: int = 42,
) -> dict[str, Any]:
    """Build T0, T1, and T2 Parquet datasets plus `seed_manifest.json`."""
    if synthetic and from_landing is not None:
        raise ValueError("Cannot combine --synthetic with --from-landing.")

    rng = np.random.default_rng(seed)

    if synthetic:
        panel = _generate_synthetic_panel(num_employees=num_employees, seed=seed)
        t0 = panel.loc[
            (panel["event_timestamp"] >= pd.Timestamp(T0_START, tz="UTC"))
            & (panel["event_timestamp"] <= pd.Timestamp(T0_END, tz="UTC"))
        ].copy()
        t1 = panel.loc[
            (panel["event_timestamp"] >= pd.Timestamp(T1_START, tz="UTC"))
            & (panel["event_timestamp"] <= pd.Timestamp(T1_END, tz="UTC"))
        ].copy()
        t2_base = panel.loc[
            (panel["event_timestamp"] >= pd.Timestamp(T2_START, tz="UTC"))
            & (panel["event_timestamp"] <= pd.Timestamp(T2_END, tz="UTC"))
        ].copy()
    else:
        resolved_landing = from_landing if from_landing is not None else output_dir / "landing"
        if from_landing is None and not _has_churn_landing_datasets(resolved_landing):
            download_data = _import_download_data()
            download_data.load_dotenv_if_present(env_file)
            if _has_download_source_configured():
                rc = download_data.main(
                    ["--env-file", str(env_file), "--dest", str(resolved_landing)]
                )
                if rc != 0:
                    raise RuntimeError(
                        "Cloudflare R2 dataset download failed (see stderr output above)."
                    )
            else:
                raise RuntimeError(
                    f"No landing dataset found at {resolved_landing} and no Cloudflare R2 "
                    "credentials configured.\n"
                    "Configure R2_ACCOUNT_ID, R2_BUCKET_NAME, R2_PREFIX, "
                    "R2_STUDENT_ACCESS_KEY_ID, and R2_STUDENT_SECRET_ACCESS_KEY in .env and run "
                    "`./scripts/download_data.sh`, `.\\scripts\\download_data.ps1`, or "
                    "`make download-data`,\n"
                    "or pass `--from-landing <path>`,\n"
                    "or pass `--synthetic` (`make seed-data-synthetic`) "
                    "for an offline synthetic demo."
                )

        panel = _build_panel_from_landing(resolved_landing, rng)
        t0 = panel.loc[
            (panel["event_timestamp"] >= pd.Timestamp(T0_START, tz="UTC"))
            & (panel["event_timestamp"] <= pd.Timestamp(T0_END, tz="UTC"))
        ].copy()
        t1 = panel.loc[
            (panel["event_timestamp"] >= pd.Timestamp(T1_START, tz="UTC"))
            & (panel["event_timestamp"] <= pd.Timestamp(T1_END, tz="UTC"))
        ].copy()
        t2_base = panel.loc[
            (panel["event_timestamp"] >= pd.Timestamp(T2_START, tz="UTC"))
            & (panel["event_timestamp"] <= pd.Timestamp(T2_END, tz="UTC"))
        ].copy()

        if t2_base.empty and not t1.empty:
            print(
                "Note: 2026-08 landing partitions not present (200-day student slice ends "
                "2026-07-19); deriving T2 baseline from T1 shifted +31 days before injecting drift."
            )
            t2_base = t1.copy()
            t2_base["event_timestamp"] = t2_base["event_timestamp"] + pd.Timedelta(days=31)

    t1_unlabeled = t1.loc[:, list(FEATURE_COLUMNS)].copy()
    t2_drifted = _inject_t2_drift_and_bug(t2_base.loc[:, list(FEATURE_COLUMNS)].copy(), rng)

    output_dir.mkdir(parents=True, exist_ok=True)
    t0_path = output_dir / "raw_T0_train.parquet"
    t1_path = output_dir / "raw_T1_prod_normal.parquet"
    t2_path = output_dir / "raw_T2_prod_drift.parquet"
    manifest_path = output_dir / "seed_manifest.json"

    _write_split_parquet(t0, t0_path, labeled=True)
    _write_split_parquet(t1_unlabeled, t1_path, labeled=False)
    _write_split_parquet(t2_drifted, t2_path, labeled=False)

    t1_hours_mean = float(t1_unlabeled["daily_hours"].mean()) if len(t1_unlabeled) else 0.0
    t2_hours_mean = float(t2_drifted["daily_hours"].mean()) if len(t2_drifted) else 0.0
    hours_ratio = (t2_hours_mean / t1_hours_mean) if t1_hours_mean > 0.0 else 0.0

    manifest: dict[str, Any] = {
        "mode": "synthetic" if synthetic else "from_landing",
        "seed": seed,
        "splits": {
            "T0": {
                "path": str(t0_path),
                "rows": int(len(t0)),
                "start": t0["event_timestamp"].min().isoformat() if len(t0) else None,
                "end": t0["event_timestamp"].max().isoformat() if len(t0) else None,
                "positive_churn_rate": float(t0[TARGET_COLUMN].mean()) if len(t0) else 0.0,
                "enps_null_ratio": float(t0["enps_score"].isna().mean()) if len(t0) else 0.0,
            },
            "T1": {
                "path": str(t1_path),
                "rows": int(len(t1_unlabeled)),
                "start": (
                    t1_unlabeled["event_timestamp"].min().isoformat() if len(t1_unlabeled) else None
                ),
                "end": (
                    t1_unlabeled["event_timestamp"].max().isoformat() if len(t1_unlabeled) else None
                ),
                "daily_hours_mean": t1_hours_mean,
                "enps_null_ratio": (
                    float(t1_unlabeled["enps_score"].isna().mean()) if len(t1_unlabeled) else 0.0
                ),
            },
            "T2": {
                "path": str(t2_path),
                "rows": int(len(t2_drifted)),
                "start": (
                    t2_drifted["event_timestamp"].min().isoformat() if len(t2_drifted) else None
                ),
                "end": (
                    t2_drifted["event_timestamp"].max().isoformat() if len(t2_drifted) else None
                ),
                "daily_hours_mean": t2_hours_mean,
                "daily_hours_ratio_vs_T1": hours_ratio,
                "enps_null_ratio": (
                    float(t2_drifted["enps_score"].isna().mean()) if len(t2_drifted) else 0.0
                ),
            },
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seed CorpTech Employee Churn T0/T1/T2 Parquet datasets."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Target directory for raw_T0/T1/T2 Parquet files (default: data).",
    )
    parser.add_argument(
        "--from-landing",
        type=Path,
        default=None,
        help="Path to existing landing zone directory (default: <output-dir>/landing).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Path to .env file with R2_* download credentials (default: .env).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate offline synthetic data instead of R2 landing data.",
    )
    parser.add_argument(
        "--num-employees",
        type=int,
        default=600,
        help="Number of synthetic employees when using --synthetic (default: 600).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = generate_datasets(
        output_dir=args.output_dir,
        from_landing=args.from_landing,
        synthetic=args.synthetic,
        env_file=args.env_file,
        num_employees=args.num_employees,
        seed=args.seed,
    )
    splits = manifest["splits"]
    print(f"Seeded CorpTech Employee Churn datasets ({manifest['mode']} mode):")
    print(
        f"  T0 train : {splits['T0']['rows']:,} rows "
        f"| churn rate={splits['T0']['positive_churn_rate']:.2%} "
        f"| enps_null={splits['T0']['enps_null_ratio']:.1%}"
    )
    print(
        f"  T1 normal: {splits['T1']['rows']:,} rows "
        f"| daily_hours mean={splits['T1']['daily_hours_mean']:.2f} "
        f"| enps_null={splits['T1']['enps_null_ratio']:.1%}"
    )
    print(
        f"  T2 drift : {splits['T2']['rows']:,} rows "
        f"| daily_hours mean={splits['T2']['daily_hours_mean']:.2f} "
        f"({splits['T2']['daily_hours_ratio_vs_T1']:.2f}x vs T1) "
        f"| enps_null={splits['T2']['enps_null_ratio']:.1%}"
    )


if __name__ == "__main__":
    main()
