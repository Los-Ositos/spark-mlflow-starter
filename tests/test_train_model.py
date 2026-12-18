"""Unit tests for Milestone 2: model candidates, profit metric, and @champion gate."""

from __future__ import annotations

import importlib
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


def test_experiment_logs_metrics_profit_plot_and_signature(tmp_path: Path) -> None:
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_experiment("test-experiment")

    df = _make_training_frame(n_rows=300)
    cutoff = "2026-05-15"
    before = df["event_timestamp"] < pd.Timestamp(cutoff, tz="UTC")
    train_df, valid_df = df[before], df[~before]

    lr = train_mod.candidates()["LogisticRegression"]
    result = train_mod.experiment("LogisticRegression", lr, train_df, valid_df, cutoff)

    expected_profit = (
        result["tp"] * train_mod.RETENTION_SAVINGS_EUR
        - result["fp"] * train_mod.INTERVENTION_COST_EUR
    )
    assert result["business_profit_eur"] == pytest.approx(expected_profit)
    assert 0.0 <= result["roc_auc"] <= 1.0
    assert 0.0 <= result["f1"] <= 1.0

    client = mlflow.MlflowClient()
    run = client.get_run(result["run_id"])
    assert "business_profit_eur" in run.data.metrics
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
            side_effect=[
                {"family": "LR", "business_profit_eur": 500_000.0, "uri": "models:/m1"},
                {"family": "LGBM", "business_profit_eur": 900_000.0, "uri": "models:/m2"},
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


def test_promotion_gate_keeps_existing_champion_if_not_beaten(tmp_path: Path) -> None:
    fake_client = MagicMock()
    fake_client.get_model_version_by_alias.return_value = SimpleNamespace(
        version="2", run_id="prev-run"
    )
    fake_client.get_run.return_value = SimpleNamespace(
        data=SimpleNamespace(metrics={"business_profit_eur": 1_200_000.0})
    )

    with (
        patch.object(train_mod, "temporal_split", return_value=(MagicMock(), MagicMock())),
        patch.object(train_mod, "candidates", return_value={"LR": object(), "LGBM": object()}),
        patch.object(
            train_mod,
            "experiment",
            side_effect=[
                {"family": "LR", "business_profit_eur": 700_000.0, "uri": "models:/m1"},
                {"family": "LGBM", "business_profit_eur": 1_127_000.0, "uri": "models:/m2"},
            ],
        ),
        patch("mlflow.set_tracking_uri"),
        patch("mlflow.set_experiment"),
        patch("mlflow.register_model") as mock_reg,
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
