"""Unit tests for `scripts/seed_data.py` time splits, schema, and drift injection."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from scripts import download_data
from scripts.seed_data import (
    FEATURE_COLUMNS,
    T0_END,
    T0_START,
    T1_END,
    T1_START,
    T2_END,
    T2_START,
    TARGET_COLUMN,
    generate_datasets,
)


def test_synthetic_seed_creates_valid_splits_and_drift(tmp_path: Path) -> None:
    manifest = generate_datasets(
        output_dir=tmp_path,
        synthetic=True,
        num_employees=40,
        seed=42,
    )

    t0_path = tmp_path / "raw_T0_train.parquet"
    t1_path = tmp_path / "raw_T1_prod_normal.parquet"
    t2_path = tmp_path / "raw_T2_prod_drift.parquet"
    manifest_path = tmp_path / "seed_manifest.json"

    assert t0_path.is_file()
    assert t1_path.is_file()
    assert t2_path.is_file()
    assert manifest_path.is_file()
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest

    df_t0 = pd.read_parquet(t0_path)
    df_t1 = pd.read_parquet(t1_path)
    df_t2 = pd.read_parquet(t2_path)

    # Schema & target presence
    assert list(df_t0.columns) == [*FEATURE_COLUMNS, TARGET_COLUMN]
    assert list(df_t1.columns) == list(FEATURE_COLUMNS)
    assert list(df_t2.columns) == list(FEATURE_COLUMNS)
    assert TARGET_COLUMN not in df_t1.columns
    assert TARGET_COLUMN not in df_t2.columns

    # UTC timestamps and non-overlapping chronological splits
    for frame in (df_t0, df_t1, df_t2):
        assert isinstance(frame["event_timestamp"].dtype, pd.DatetimeTZDtype)
        assert str(frame["event_timestamp"].dt.tz) == "UTC"

    assert df_t0["event_timestamp"].min() >= pd.Timestamp(T0_START, tz="UTC")
    assert df_t0["event_timestamp"].max() <= pd.Timestamp(T0_END, tz="UTC")
    assert df_t1["event_timestamp"].min() >= pd.Timestamp(T1_START, tz="UTC")
    assert df_t1["event_timestamp"].max() <= pd.Timestamp(T1_END, tz="UTC")
    assert df_t2["event_timestamp"].min() >= pd.Timestamp(T2_START, tz="UTC")
    assert df_t2["event_timestamp"].max() <= pd.Timestamp(T2_END, tz="UTC")

    # T0 target values & positive rate
    assert set(df_t0[TARGET_COLUMN].unique()).issubset({0, 1})
    churn_rate = float(df_t0[TARGET_COLUMN].mean())
    assert 0.05 <= churn_rate <= 0.35

    # T2 covariate shift (+40% daily_hours) & 15% enps_score NULL bug
    hours_ratio = float(df_t2["daily_hours"].mean()) / float(df_t1["daily_hours"].mean())
    assert 1.35 <= hours_ratio <= 1.45

    assert float(df_t0["enps_score"].isna().mean()) == 0.0
    assert float(df_t1["enps_score"].isna().mean()) == 0.0
    enps_null_ratio = float(df_t2["enps_score"].isna().mean())
    assert 0.13 <= enps_null_ratio <= 0.17


def test_synthetic_seed_is_deterministic(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    generate_datasets(output_dir=dir_a, synthetic=True, num_employees=25, seed=99)
    generate_datasets(output_dir=dir_b, synthetic=True, num_employees=25, seed=99)

    for filename in (
        "raw_T0_train.parquet",
        "raw_T1_prod_normal.parquet",
        "raw_T2_prod_drift.parquet",
    ):
        pd.testing.assert_frame_equal(
            pd.read_parquet(dir_a / filename),
            pd.read_parquet(dir_b / filename),
        )


def test_from_landing_converter_produces_matching_schema_and_drift(
    tmp_path: Path, sample_landing_dir: Path
) -> None:
    out_dir = tmp_path / "out"
    manifest = generate_datasets(output_dir=out_dir, from_landing=sample_landing_dir, seed=42)

    assert manifest["mode"] == "from_landing"

    df_t0 = pd.read_parquet(out_dir / "raw_T0_train.parquet")
    df_t1 = pd.read_parquet(out_dir / "raw_T1_prod_normal.parquet")
    df_t2 = pd.read_parquet(out_dir / "raw_T2_prod_drift.parquet")

    assert list(df_t0.columns) == [*FEATURE_COLUMNS, TARGET_COLUMN]
    assert list(df_t1.columns) == list(FEATURE_COLUMNS)
    assert list(df_t2.columns) == list(FEATURE_COLUMNS)

    # T0 captures positive churn signal from EMP_0002 termination_date (2026-07-18) on 2026-06-22
    assert df_t0[TARGET_COLUMN].sum() >= 1

    hours_ratio = float(df_t2["daily_hours"].mean()) / float(df_t1["daily_hours"].mean())
    assert 1.35 <= hours_ratio <= 1.45

    enps_null_ratio = float(df_t2["enps_score"].isna().mean())
    assert 0.12 <= enps_null_ratio <= 0.18
    assert df_t0["months_since_promotion"].isna().sum() == 0
    assert df_t0["compa_ratio"].isna().sum() == 0


def test_from_landing_handles_empty_last_promotion_date(
    tmp_path: Path, sample_landing_dir: Path
) -> None:
    landing_copy = tmp_path / "landing_missing_promo"
    shutil.copytree(sample_landing_dir, landing_copy)

    for csv_path in (landing_copy / "employees").glob("date=*/part-*.csv"):
        df = pd.read_csv(csv_path)
        df.loc[df["emp_id"] == "EMP_0001", "last_promotion_date"] = ""
        df.to_csv(csv_path, index=False)

    out_dir = tmp_path / "out"
    manifest = generate_datasets(output_dir=out_dir, from_landing=landing_copy, seed=42)
    assert manifest["mode"] == "from_landing"

    df_t0 = pd.read_parquet(out_dir / "raw_T0_train.parquet")
    assert df_t0["months_since_promotion"].isna().sum() == 0
    assert (df_t0["months_since_promotion"] >= 0).all()


def test_from_landing_does_not_backfill_future_surveys(
    tmp_path: Path, sample_landing_dir: Path
) -> None:
    landing_copy = tmp_path / "landing_survey_leak"
    shutil.copytree(sample_landing_dir, landing_copy)

    # Move EMP_0001's earliest survey to 2026-02-10 with a distinct score of 1.0
    survey_root = landing_copy / "employee_surveys"
    for p in survey_root.glob("date=*/part-*.jsonl"):
        p.unlink()
    for d in survey_root.glob("date=*"):
        d.rmdir()
    wave_dir = survey_root / "date=2026-02-10"
    wave_dir.mkdir(parents=True)
    record = {
        "survey_id": "SRV_LATE",
        "emp_id": "EMP_0001",
        "submitted_at": "2026-02-10T10:00:00Z",
        "enps_score": 1.0,
        "answers": [
            {"question_id": "Q01", "score": 1.0},
            {"question_id": "Q02", "score": 1.0},
            {"question_id": "Q03", "score": 1.0},
            {"question_id": "Q04", "score": 1.0},
            {"question_id": "Q05", "score": 1.0},
        ],
    }
    (wave_dir / "part-000.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    generate_datasets(output_dir=out_dir, from_landing=landing_copy, seed=42)
    df_t0 = pd.read_parquet(out_dir / "raw_T0_train.parquet")
    emp1 = df_t0[df_t0["emp_id"] == "EMP_0001"].sort_values("event_timestamp")
    before_survey = emp1[emp1["event_timestamp"] < pd.Timestamp("2026-02-10", tz="UTC")]
    after_survey = emp1[emp1["event_timestamp"] >= pd.Timestamp("2026-02-10", tz="UTC")]

    assert not before_survey.empty
    assert (before_survey["enps_score"] == 5.0).all()  # neutral pre-Wave-1 default, not 1.0
    assert (after_survey["enps_score"] == 1.0).all()


def test_default_seed_uses_existing_local_landing_dir(
    tmp_path: Path, sample_landing_dir: Path
) -> None:
    out_dir = tmp_path / "out"
    shutil.copytree(sample_landing_dir, out_dir / "landing")
    manifest = generate_datasets(output_dir=out_dir, env_file=tmp_path / "missing.env", seed=42)

    assert manifest["mode"] == "from_landing"
    assert (out_dir / "raw_T0_train.parquet").is_file()
    assert (out_dir / "raw_T1_prod_normal.parquet").is_file()
    assert (out_dir / "raw_T2_prod_drift.parquet").is_file()


def test_default_seed_triggers_r2_download_when_configured(
    tmp_path: Path, sample_landing_dir: Path, monkeypatch
) -> None:
    monkeypatch.setenv("R2_ACCOUNT_ID", "acct")
    monkeypatch.setenv("R2_BUCKET_NAME", "bucket")
    monkeypatch.setenv("R2_PREFIX", "course-2026")
    monkeypatch.setenv("R2_STUDENT_ACCESS_KEY_ID", "ak")
    monkeypatch.setenv("R2_STUDENT_SECRET_ACCESS_KEY", "sk")

    calls: list[list[str]] = []

    def fake_download_main(argv: list[str] | None = None) -> int:
        assert argv is not None
        calls.append(argv)
        dest_idx = argv.index("--dest") + 1
        dest_dir = Path(argv[dest_idx])
        shutil.copytree(sample_landing_dir, dest_dir, dirs_exist_ok=True)
        return 0

    monkeypatch.setattr(download_data, "main", fake_download_main)

    out_dir = tmp_path / "out"
    manifest = generate_datasets(output_dir=out_dir, env_file=tmp_path / "missing.env", seed=42)

    assert manifest["mode"] == "from_landing"
    assert len(calls) == 1
    assert "--dest" in calls[0]
    assert Path(calls[0][calls[0].index("--dest") + 1]) == out_dir / "landing"


def test_default_seed_fails_with_clear_message_when_no_landing_or_r2(
    tmp_path: Path, monkeypatch
) -> None:
    for var in (
        "R2_ACCOUNT_ID",
        "R2_BUCKET_NAME",
        "R2_STUDENT_ACCESS_KEY_ID",
        "R2_STUDENT_SECRET_ACCESS_KEY",
        "DATASET_DOWNLOAD_URL",
    ):
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(RuntimeError, match="R2_ACCOUNT_ID") as exc_info:
        generate_datasets(output_dir=tmp_path, env_file=tmp_path / "missing.env")

    assert "--synthetic" in str(exc_info.value)
