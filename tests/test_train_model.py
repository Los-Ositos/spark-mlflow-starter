"""Unit tests for Milestone 2: model candidates, profit metric, and @champion gate."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST

train_mod = importlib.import_module("src.02_train_model")


def _make_training_frame(n_rows: int = 400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-01", periods=n_rows, freq="D", tz="UTC")
    # First half before cutoff 2026-05-15, second half after.
    half = n_rows // 2
    ts = list(dates[:half]) + list(
        pd.date_range("2026-05-15", periods=n_rows - half, freq="D", tz="UTC")
    )
    daily_hours = rng.uniform(4.0, 12.0, size=n_rows)
    enps = rng.integers(0, 11, size=n_rows).astype(float)
    churn_prob = np.where((daily_hours > 9.5) & (enps < 4.0), 0.75, 0.05)
    target = (rng.random(n_rows) < churn_prob).astype(int)
    # Guarantee both classes appear in train and validation splits.
    target[0], target[1] = 0, 1
    target[half], target[half + 1] = 0, 1

    return pd.DataFrame(
        {
            "emp_id": [f"EMP_{i % 20:04d}" for i in range(n_rows)],
            "event_timestamp": ts,
            "department": rng.choice(["Engineering", "Consulting", "Data"], size=n_rows),
            "seniority_level": rng.choice(["Junior", "Senior", "Lead"], size=n_rows),
            "work_mode": rng.choice(["Hybrid", "Remote", "Onsite"], size=n_rows),
            "overtime_days_7d": rng.integers(0, 6, size=n_rows),
            "weekend_work_days_30d": rng.integers(0, 4, size=n_rows),
            "avg_daily_hours_7d": daily_hours,
            "avg_daily_hours_30d": daily_hours * 0.95,
            "avg_billable_ratio_30d": rng.uniform(0.3, 1.0, size=n_rows),
            "hourly_rate_eur": rng.uniform(30.0, 100.0, size=n_rows),
            "compa_ratio": rng.uniform(0.8, 1.2, size=n_rows),
            "tenure_years": rng.uniform(0.5, 8.0, size=n_rows),
            "months_since_promotion": rng.uniform(1.0, 48.0, size=n_rows),
            "distance_km": rng.uniform(1.0, 50.0, size=n_rows),
            "daily_hours": daily_hours,
            "billable_ratio": rng.uniform(0.3, 1.0, size=n_rows),
            "enps_score": enps,
            "work_life_balance": rng.integers(1, 6, size=n_rows).astype(float),
            "compensation_fairness": rng.integers(1, 6, size=n_rows).astype(float),
            "manager_support": rng.integers(1, 6, size=n_rows).astype(float),
            "career_growth": rng.integers(1, 6, size=n_rows).astype(float),
            train_mod.TARGET: target,
        }
    )


def test_candidates_include_two_distinct_model_families() -> None:
    models = train_mod.candidates()
    assert len(models) >= 3
    assert "LogisticRegression" in models
    assert "LightGBM" in models
    assert "LightGBM_Calibrated" in models
    assert "LogisticRegression_Contender" in models


def test_outreach_allows_contact_on_day_30_and_uses_that_days_label() -> None:
    validation = pd.DataFrame(
        {
            "emp_id": ["A", "B", "A", "A", "A", "A"],
            "event_timestamp": pd.to_datetime(
                [
                    "2026-03-31",
                    "2026-03-02",
                    "2026-03-30",
                    "2026-03-01",
                    "2026-04-01",
                    "2026-02-28",
                ],
                utc=True,
            ),
            train_mod.TARGET: [1, 1, 1, 0, 0, 1],
        },
        index=[90, 91, 92, 93, 94, 95],
    )

    assert train_mod.outreach_metrics(validation, np.array([1, 1, 1, 1, 1, 0])) == {
        "business_profit_eur": 24_000.0,
        "outreach_tp": 2,
        "outreach_fp": 1,
    }
    assert train_mod.outreach_metrics(validation, np.zeros(len(validation))) == {
        "business_profit_eur": 0.0,
        "outreach_tp": 0,
        "outreach_fp": 0,
    }


def test_observation_end_uses_real_t1_and_ignores_shifted_t2(tmp_path: Path) -> None:
    raw = tmp_path / "raw_T0_train.parquet"
    assert train_mod.observed_through(raw) is None
    manifest = {
        "mode": "from_landing",
        "splits": {
            "T0": {"path": "data/raw_T0_train.parquet"},
            "T1": {"end": "2026-07-19T00:00:00+00:00"},
            "T2": {"end": "2026-08-19T00:00:00+00:00"},
        },
    }
    path = tmp_path / "seed_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert train_mod.observed_through(raw) == "2026-07-19"
    assert train_mod.observed_through(tmp_path / "other.parquet") is None
    manifest["mode"] = "synthetic"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert train_mod.observed_through(raw) is None


def test_fully_observed_metrics_include_last_mature_day_and_exclude_partial_labels() -> None:
    valid = pd.DataFrame(
        {
            "emp_id": ["A", "B", "C", "D"],
            "event_timestamp": pd.to_datetime(
                ["2026-06-20", "2026-06-19", "2026-06-18", "2026-06-30"], utc=True
            ),
            train_mod.TARGET: [1, 0, 1, 0],
        },
        index=[13, 9, 6, 8],
    )
    pred = np.ones(4, dtype=int)
    proba = np.array([0.3, 0.4, 0.8, 0.9])
    metrics = train_mod.fully_observed_metrics(valid, pred, proba, "2026-07-19")
    assert metrics["fully_observed_rows"] == 2
    assert metrics["fully_observed_outreach_tp"] == 1
    assert metrics["fully_observed_outreach_fp"] == 1
    assert metrics["fully_observed_business_profit_eur"] == 11_000
    assert metrics["fully_observed_roc_auc"] == 1.0
    assert metrics["fully_observed_f1"] == pytest.approx(2 / 3)
    assert train_mod.fully_observed_metrics(valid, pred, proba, "2026-06-01") == {
        "fully_observed_rows": 0
    }


def test_experiment_logs_metrics_profit_plot_and_signature(tmp_path: Path) -> None:
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_experiment("test-experiment")

    df = _make_training_frame(n_rows=300)
    cutoff = "2026-05-15"
    before = df["event_timestamp"] < pd.Timestamp(cutoff, tz="UTC")
    train_df, valid_df = df[before], df[~before]

    lr = train_mod.candidates()["LogisticRegression"]
    result = train_mod.experiment(
        "LogisticRegression", lr, train_df, valid_df, cutoff, outcomes_through="2026-07-19"
    )

    expected_profit = (
        result["outreach_tp"] * train_mod.RETENTION_SAVINGS_EUR
        - result["outreach_fp"] * train_mod.INTERVENTION_COST_EUR
    )
    assert result["business_profit_eur"] == pytest.approx(expected_profit)
    assert 0.0 <= result["roc_auc"] <= 1.0
    assert 0.0 <= result["f1"] <= 1.0

    client = mlflow.MlflowClient()
    run = client.get_run(result["run_id"])
    assert run.data.metrics["business_profit_eur"] == pytest.approx(expected_profit)
    assert run.data.params["outcomes_through"] == "2026-07-19"
    expected_rows = (valid_df["event_timestamp"] <= pd.Timestamp("2026-06-19", tz="UTC")).sum()
    assert run.data.metrics["fully_observed_rows"] == expected_rows
    assert (
        run.data.metrics["fully_observed_business_profit_eur"]
        == result["fully_observed_business_profit_eur"]
    )
    assert "employee_day_profit_eur" in run.data.metrics
    assert run.data.params["outreach_cooldown_days"] == "30"
    assert "roc_auc" in run.data.metrics
    assert "f1" in run.data.metrics
    artifacts = [a.path for a in client.list_artifacts(result["run_id"])]
    assert "feature_importance.png" in artifacts


def test_promotion_gate_registers_first_champion_when_missing(tmp_path: Path) -> None:
    fake_client = MagicMock()
    fake_client.get_model_version_by_alias.side_effect = MlflowException(
        "not found", error_code=RESOURCE_DOES_NOT_EXIST
    )
    fake_client.get_model_version.return_value = SimpleNamespace(version="1")

    with (
        patch.object(train_mod, "temporal_split", return_value=(MagicMock(), MagicMock())),
        patch.object(train_mod, "candidates", return_value={"LR": object(), "LGBM": object()}),
        patch.object(
            train_mod,
            "experiment",
            # The sensitivity slice reverses the ranking. The required full split still wins.
            side_effect=[
                {
                    "family": "LR",
                    "business_profit_eur": 500_000.0,
                    "fully_observed_business_profit_eur": 150_000.0,
                    "uri": "models:/m1",
                },
                {
                    "family": "LGBM",
                    "business_profit_eur": 900_000.0,
                    "fully_observed_business_profit_eur": 20_000.0,
                    "uri": "models:/m2",
                },
            ],
        ),
        patch("mlflow.set_tracking_uri"),
        patch("mlflow.set_experiment"),
        patch("mlflow.register_model", return_value=SimpleNamespace(version="1")) as mock_reg,
        patch("mlflow.MlflowClient", return_value=fake_client),
    ):
        train_mod.run(
            entity_input=tmp_path / "t0.parquet",
            feast_repo=tmp_path,
            experiment_name="exp",
            model_name="corptech_employee_churn",
            champion_alias="champion",
            cutoff_date="2026-05-15",
        )

    mock_reg.assert_called_once_with("models:/m2", "corptech_employee_churn")
    fake_client.set_registered_model_alias.assert_called_once_with(
        "corptech_employee_churn", "champion", "1"
    )


@pytest.mark.parametrize("challenger_profit", [12_000.0, 13_000.0, 14_000.0])
def test_promotion_gate_rescores_existing_champion(
    tmp_path: Path, challenger_profit: float
) -> None:
    fake_client = MagicMock()
    fake_client.get_model_version_by_alias.return_value = SimpleNamespace(
        version="2", run_id="prev-run"
    )
    fake_client.get_run.return_value = SimpleNamespace(
        data=SimpleNamespace(metrics={"business_profit_eur": 1_127_000.0})
    )
    validation = _make_training_frame(n_rows=8).iloc[:2]
    incumbent = MagicMock()
    incumbent.predict.return_value = np.array([0, 1])

    with (
        patch.object(train_mod, "temporal_split", return_value=(MagicMock(), validation)),
        patch.object(train_mod, "candidates", return_value={"LR": object(), "LGBM": object()}),
        patch.object(
            train_mod,
            "experiment",
            side_effect=[
                {"family": "LR", "business_profit_eur": 11_000.0, "uri": "models:/m1"},
                {"family": "LGBM", "business_profit_eur": challenger_profit, "uri": "models:/m2"},
            ],
        ),
        patch("mlflow.set_tracking_uri"),
        patch("mlflow.set_experiment"),
        patch("mlflow.sklearn.load_model", return_value=incumbent) as mock_load,
        patch("mlflow.register_model", return_value=SimpleNamespace(version="3")) as mock_reg,
        patch("mlflow.MlflowClient", return_value=fake_client),
    ):
        train_mod.run(
            entity_input=tmp_path / "t0.parquet",
            feast_repo=tmp_path,
            experiment_name="exp",
            model_name="corptech_employee_churn",
            champion_alias="champion",
            cutoff_date="2026-05-15",
        )

    mock_load.assert_called_once_with("models:/corptech_employee_churn/2")
    pd.testing.assert_frame_equal(
        incumbent.predict.call_args.args[0], validation[train_mod.FEATURES]
    )
    fake_client.get_run.assert_not_called()
    if challenger_profit > 13_000.0:
        mock_reg.assert_called_once_with("models:/m2", "corptech_employee_churn")
        fake_client.set_registered_model_alias.assert_called_once_with(
            "corptech_employee_churn", "champion", "3"
        )
    else:
        mock_reg.assert_not_called()
        fake_client.set_registered_model_alias.assert_not_called()


def test_promotion_gate_registers_champion_when_alias_missing_on_existing_model(
    tmp_path: Path,
) -> None:
    from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE

    fake_client = MagicMock()
    fake_client.get_model_version_by_alias.side_effect = MlflowException(
        "Registered model alias champion not found.", error_code=INVALID_PARAMETER_VALUE
    )

    with (
        patch.object(train_mod, "temporal_split", return_value=(MagicMock(), MagicMock())),
        patch.object(train_mod, "candidates", return_value={"LR": object()}),
        patch.object(
            train_mod,
            "experiment",
            return_value={"family": "LR", "business_profit_eur": 1_258_000.0, "uri": "models:/m1"},
        ),
        patch("mlflow.set_tracking_uri"),
        patch("mlflow.set_experiment"),
        patch("mlflow.register_model", return_value=SimpleNamespace(version="4")) as mock_reg,
        patch("mlflow.MlflowClient", return_value=fake_client),
    ):
        train_mod.run(
            entity_input=tmp_path / "t0.parquet",
            feast_repo=tmp_path,
            experiment_name="exp",
            model_name="corptech_employee_churn",
            champion_alias="champion",
            cutoff_date="2026-05-15",
        )

    mock_reg.assert_called_once_with("models:/m1", "corptech_employee_churn")
    fake_client.set_registered_model_alias.assert_called_once_with(
        "corptech_employee_churn", "champion", "4"
    )
