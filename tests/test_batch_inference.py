"""Unit tests for Milestone 3: decoupled batch inference via MLflow @champion."""

from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

infer_mod = importlib.import_module("src.03_batch_inference")
REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_batch_df(
    n_employees: int = 5, n_days: int = 10, enps_null_rate: float = 0.0
) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []
    dates = pd.date_range("2026-07-01", periods=n_days, freq="D", tz="UTC")
    for e_idx in range(n_employees):
        emp_id = f"EMP_{e_idx + 1:04d}"
        for d_idx, ts in enumerate(dates):
            daily_hours = 10.0 if (d_idx % 3 == 0) else 7.0
            enps = np.nan if (enps_null_rate > 0 and rng.random() < enps_null_rate) else 6.0
            rows.append(
                {
                    "emp_id": emp_id,
                    "event_timestamp": ts,
                    "department": "Engineering",
                    "seniority_level": "Senior",
                    "work_mode": "Hybrid",
                    "hourly_rate_eur": 55.0,
                    "compa_ratio": 1.0,
                    "tenure_years": 3.5,
                    "months_since_promotion": 18.0,
                    "distance_km": 12.0,
                    "daily_hours": daily_hours,
                    "is_weekend_work": int(d_idx in (5, 6)),
                    "billable_ratio": 0.8,
                    "enps_score": enps,
                    "work_life_balance": 3.0,
                    "compensation_fairness": 3.0,
                    "manager_support": 3.0,
                    "career_growth": 3.0,
                }
            )
    return pd.DataFrame(rows)


def _build_mock_pyfunc_model(train_df: pd.DataFrame, feature_cols: list[str]) -> SimpleNamespace:
    num_cols = [c for c in feature_cols if c not in ("department", "seniority_level", "work_mode")]
    cat_cols = [c for c in feature_cols if c in ("department", "seniority_level", "work_mode")]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    clf = Pipeline([("prep", preprocessor), ("model", LogisticRegression(max_iter=200))])
    y = (np.arange(len(train_df)) % 5 == 0).astype(int)
    clf.fit(train_df[feature_cols], y)

    schema_inputs = [SimpleNamespace(name=col) for col in feature_cols]
    metadata = SimpleNamespace(get_input_schema=lambda: SimpleNamespace(inputs=schema_inputs))
    return SimpleNamespace(
        metadata=metadata,
        _model_impl=SimpleNamespace(sklearn_model=clf),
        predict=clf.predict,
    )


def test_batch_inference_is_decoupled_from_training_module() -> None:
    source = (REPO_ROOT / "src" / "03_batch_inference.py").read_text("utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "02_train_model" not in alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert "02_train_model" not in node.module


def test_compute_rolling_features_matches_expected_windows() -> None:
    df = _make_batch_df(n_employees=2, n_days=10)
    enriched = infer_mod.compute_rolling_features(df)

    assert len(enriched) == len(df)
    for col in (
        "avg_daily_hours_7d",
        "avg_daily_hours_30d",
        "overtime_days_7d",
        "weekend_work_days_30d",
        "avg_billable_ratio_30d",
    ):
        assert col in enriched.columns
        assert enriched[col].isna().sum() == 0

    emp1 = enriched[enriched["emp_id"] == "EMP_0001"].reset_index(drop=True)
    # Day 0: hours=10.0 (> 9.0) -> 7d avg = 10.0, overtime_days_7d = 1
    assert emp1.loc[0, "avg_daily_hours_7d"] == 10.0
    assert emp1.loc[0, "overtime_days_7d"] == 1.0
    # Day 6 (7-day window days 0..6): days 0,3,6 have 10.0 (3 overtime days), days 1,2,4,5 have 7.0
    assert emp1.loc[6, "overtime_days_7d"] == 3.0
    assert emp1.loc[6, "weekend_work_days_30d"] == 2.0


def test_run_scores_t2_with_enps_nulls_without_crashing_and_preserves_raw_nulls(
    tmp_path: Path,
) -> None:
    train_df = infer_mod.compute_rolling_features(_make_batch_df(n_employees=4, n_days=10))
    feature_cols = [
        "department",
        "seniority_level",
        "work_mode",
        "daily_hours",
        "enps_score",
        "avg_daily_hours_7d",
        "avg_daily_hours_30d",
        "overtime_days_7d",
        "weekend_work_days_30d",
        "avg_billable_ratio_30d",
    ]
    mock_model = _build_mock_pyfunc_model(train_df, feature_cols)

    t2_df = _make_batch_df(n_employees=4, n_days=10, enps_null_rate=0.25)
    expected_nulls = int(t2_df["enps_score"].isna().sum())
    assert expected_nulls > 0

    in_path = tmp_path / "raw_T2_prod_drift.parquet"
    out_path = tmp_path / "predictions_T2_drift.parquet"
    t2_df.to_parquet(in_path, index=False)

    with (
        patch.object(infer_mod.mlflow.pyfunc, "load_model", return_value=mock_model) as mock_load,
        patch.object(infer_mod, "resolve_model_version", return_value="2"),
    ):
        scored = infer_mod.run(
            input_path=in_path,
            output_path=out_path,
            batch_name="T2_drift",
            model_uri="models:/corptech_employee_churn@champion",
        )

    mock_load.assert_called_once_with("models:/corptech_employee_churn@champion")
    assert out_path.is_file()
    loaded = pd.read_parquet(out_path)
    assert len(loaded) == len(t2_df)
    assert len(scored) == len(t2_df)
    assert loaded["prediction"].isna().sum() == 0
    assert loaded["prediction_proba"].isna().sum() == 0
    assert set(loaded["prediction"].unique()).issubset({0, 1})
    assert ((loaded["prediction_proba"] >= 0.0) & (loaded["prediction_proba"] <= 1.0)).all()
    assert loaded["batch_name"].iloc[0] == "T2_drift"
    assert loaded["model_uri"].iloc[0] == "models:/corptech_employee_churn@champion"
    assert loaded["model_version"].iloc[0] == "2"
    # Raw enps_score NULLs MUST be preserved for Milestone 4 DQ monitoring!
    assert int(loaded["enps_score"].isna().sum()) == expected_nulls


def test_compute_rolling_features_carries_forward_prior_history() -> None:
    history_dates = pd.date_range("2026-06-25", periods=6, freq="D", tz="UTC")
    history_df = pd.DataFrame(
        {
            "emp_id": ["EMP_0001"] * 6,
            "event_timestamp": history_dates,
            "daily_hours": [4.0] * 6,
            "is_weekend_work": [0] * 6,
            "billable_ratio": [0.5] * 6,
        }
    )
    batch_df = pd.DataFrame(
        {
            "emp_id": ["EMP_0001"],
            "event_timestamp": [pd.Timestamp("2026-07-01", tz="UTC")],
            "daily_hours": [11.0],
            "is_weekend_work": [1],
            "billable_ratio": [1.0],
        }
    )

    enriched = infer_mod.compute_rolling_features(batch_df, history_df=history_df)
    assert len(enriched) == 1
    # 7-day window on 2026-07-01 includes 6 prior days at 4.0 + today at 11.0 => 35 / 7 = 5.0
    assert enriched.loc[0, "avg_daily_hours_7d"] == 5.0
    assert enriched.loc[0, "overtime_days_7d"] == 1.0
    assert enriched.loc[0, "weekend_work_days_30d"] == 1.0


def test_t2_inference_uses_last_29_employee_rows_across_two_files(tmp_path: Path) -> None:
    t0 = _make_batch_df(n_employees=1, n_days=15)
    t0["event_timestamp"] -= pd.Timedelta(days=15)
    t0["daily_hours"] = 8.0
    t0["is_weekend_work"] = 1
    t0["billable_ratio"] = 0.25
    # T0 has a label that T1 lacks. Inference reads only the fields needed for windows.
    t0["churned_within_30d"] = 1
    t1 = _make_batch_df(n_employees=1, n_days=19)
    t1["daily_hours"] = 4.0
    t1["is_weekend_work"] = 0
    t1["billable_ratio"] = 0.5
    batch = _make_batch_df(n_employees=1, n_days=2)
    batch["event_timestamp"] += pd.Timedelta(days=31)
    batch["daily_hours"] = [10.0, 20.0]
    batch["billable_ratio"] = 1.0
    batch = batch.iloc[::-1].reset_index(drop=True)
    t0_file, t1_file, batch_file = (tmp_path / name for name in ("t0.pq", "t1.pq", "batch.pq"))
    t0.to_parquet(t0_file, index=False)
    t1.to_parquet(t1_file, index=False)
    batch.to_parquet(batch_file, index=False)
    cli = [
        "infer",
        "--input",
        str(batch_file),
        "--output",
        str(tmp_path / "out.parquet"),
        "--batch-name",
        "T2_drift",
        "--history",
        str(t1_file),
        "--history",
        str(t0_file),
    ]
    with (
        patch.object(sys, "argv", cli),
        patch.object(infer_mod.mlflow.pyfunc, "load_model"),
        patch.object(infer_mod, "resolve_model_version", return_value="1"),
        patch.object(infer_mod, "score_dataframe", return_value=(np.zeros(2), np.zeros(2))),
    ):
        args = infer_mod.parse_args()
        scored = infer_mod.run(
            args.input, args.output, args.batch_name, args.model_uri, args.history
        )

    assert scored["event_timestamp"].tolist() == batch["event_timestamp"].tolist()
    assert "churned_within_30d" not in scored
    first = scored.iloc[1]
    assert first.avg_daily_hours_30d == pytest.approx((10 * 8 + 19 * 4 + 10) / 30)
    assert first.avg_daily_hours_7d == pytest.approx((6 * 4 + 10) / 7)
    assert first.avg_billable_ratio_30d == pytest.approx((10 * 0.25 + 19 * 0.5 + 1) / 30)
    assert first.weekend_work_days_30d == 10
    assert scored.iloc[0].weekend_work_days_30d == 9


def test_history_discards_future_and_duplicate_rows_and_rejects_conflicting_keys() -> None:
    raw = _make_batch_df(n_employees=1, n_days=3)
    history = raw.iloc[[0, 0, 1, 2]].copy()
    history["daily_hours"] = [4.0, 4.0, 20.0, 20.0]
    batch = raw.iloc[[1]].copy()
    result = infer_mod.compute_rolling_features(batch, history)
    assert result.loc[0, "avg_daily_hours_30d"] == 5.5
    history.iloc[0, history.columns.get_loc("daily_hours")] = 8.0
    with pytest.raises(ValueError, match="Conflicting history"):
        infer_mod.compute_rolling_features(batch, history)
