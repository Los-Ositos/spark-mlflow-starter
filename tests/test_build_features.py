"""Milestone 1 checks: rolling windows, Feast definitions and point-in-time verification."""

from __future__ import annotations

import importlib
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from feature_repo.features import FEATURES, employee, rolling_features, source, view

build = importlib.import_module("src.01_build_features")

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_feast_definitions_match_offline_table() -> None:
    assert employee.join_key == "emp_id"
    assert view.name == "employee_churn_features"
    assert view.online is True
    assert view.ttl == timedelta(days=365)
    names = {field.name for field in view.schema}
    assert set(build.ROLLING) <= names
    assert set(FEATURES) <= names
    assert "churned_within_30d" not in names
    assert source.timestamp_field == "event_timestamp"
    assert source.created_timestamp_column == "created_timestamp"


def test_rolling_features_match_reference_for_every_day() -> None:
    build_module = importlib.import_module("src.01_build_features")
    spark = build_module.get_spark_session("test-m1-every-day", master="local[1]")
    n_days = 35
    hours = [10.0 if day % 2 == 0 else 6.0 for day in range(n_days)]
    hours[-1] = 1000.0  # a spike on the last day must not reach any earlier row
    rows = [
        (emp, START + timedelta(days=day), hours[day] + offset, int(day % 7 in (5, 6)), 0.5)
        for emp, offset in (("A", 0.0), ("B", 100.0))
        for day in range(n_days)
    ]
    try:
        frame = spark.createDataFrame(
            rows, ["emp_id", "event_timestamp", "daily_hours", "is_weekend_work", "billable_ratio"]
        )
        result = rolling_features(frame).toPandas()
    finally:
        spark.stop()

    emp_a = result[result["emp_id"] == "A"].sort_values("event_timestamp").reset_index(drop=True)
    assert len(result) == len(rows)
    for day in range(n_days):
        week = hours[max(0, day - 6) : day + 1]
        month = hours[max(0, day - 29) : day + 1]
        row = emp_a.iloc[day]
        assert row["avg_daily_hours_7d"] == pytest.approx(sum(week) / len(week))
        assert row["avg_daily_hours_30d"] == pytest.approx(sum(month) / len(month))
        assert row["overtime_days_7d"] == sum(h > 9.0 for h in week)
        assert row["weekend_work_days_30d"] == sum(
            d % 7 in (5, 6) for d in range(max(0, day - 29), day + 1)
        )
        assert row["avg_billable_ratio_30d"] == pytest.approx(0.5)
    # Employee B has +100 h on every day: partitions must not mix employees.
    assert emp_a["avg_daily_hours_30d"].iloc[:-1].max() < 100


def _checks(n_days: int = 10) -> pd.DataFrame:
    rows = []
    for emp in ("A", "B"):
        for day in range(n_days):
            value = float(day + (100 if emp == "B" else 0))
            rows.append(
                {
                    "emp_id": emp,
                    "event_timestamp": pd.Timestamp(START + timedelta(days=day)),
                    **{name: value for name in build.ROLLING},
                }
            )
    return pd.DataFrame(rows)


class _Result:
    def __init__(self, frame: pd.DataFrame) -> None:
        self._frame = frame

    def to_df(self) -> pd.DataFrame:
        return self._frame


class FakeStore:
    """Point-in-time join over an in-memory table; `leak=True` peeks one day ahead."""

    def __init__(self, table: pd.DataFrame, leak: bool = False, drop_rows: int = 0) -> None:
        self.table = table.sort_values("event_timestamp")
        self.leak = leak
        self.drop_rows = drop_rows

    def get_historical_features(self, entity_df, features):
        names = [ref.split(":", 1)[1] for ref in features]
        lookup = entity_df.copy()
        lookup["_asof"] = lookup["event_timestamp"] + (
            timedelta(days=1) if self.leak else timedelta(0)
        )
        lookup = lookup.sort_values("_asof")
        table = self.table.rename(columns={"event_timestamp": "_asof"})[["emp_id", "_asof", *names]]
        joined = pd.merge_asof(lookup, table, on="_asof", by="emp_id", direction="backward")
        joined = joined.drop(columns="_asof")
        if self.drop_rows:
            joined = joined.iloc[self.drop_rows :]
        return _Result(joined)


REFS = [f"employee_churn_features:{name}" for name in build.ROLLING]


def test_offline_table_check_rejects_duplicates_and_nulls() -> None:
    checks = _checks()
    build.verify_offline_table(checks)
    with pytest.raises(ValueError, match="duplicate"):
        build.verify_offline_table(pd.concat([checks, checks.iloc[[0]]]))
    with_null = checks.copy()
    with_null.loc[3, "avg_daily_hours_30d"] = None
    with pytest.raises(ValueError, match="Null"):
        build.verify_offline_table(with_null)


def test_historical_check_passes_and_detects_lost_rows() -> None:
    checks = _checks()
    build.verify_historical(FakeStore(checks), checks, REFS, size=0)
    with pytest.raises(ValueError, match="returned"):
        build.verify_historical(FakeStore(checks, drop_rows=1), checks, REFS, size=0)


def test_leakage_check_passes_point_in_time_and_catches_future_values() -> None:
    checks = _checks()
    build.verify_no_future_leakage(FakeStore(checks), checks, REFS, size=0)
    with pytest.raises(ValueError, match="Future leakage"):
        build.verify_no_future_leakage(FakeStore(checks, leak=True), checks, REFS, size=0)
