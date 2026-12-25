"""Compare temporal churn models and promote only a strict improvement in profit."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from feast import FeatureStore
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import FixedThresholdClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from feature_repo.features import CATEGORIES, COUNTS, FEATURES, NUMERIC, view
from src.common.config import Settings

TARGET = "churned_within_30d"
RETENTION_SAVINGS_EUR = 13_000.0
INTERVENTION_COST_EUR = 2_000.0
# Break-even probability for unweighted models, fixed before seeing validation labels.
THRESHOLD = INTERVENTION_COST_EUR / (INTERVENTION_COST_EUR + RETENTION_SAVINGS_EUR)
# The label looks 30 days ahead, so train rows this close to the cutoff see validation outcomes.
LABEL_HORIZON_DAYS = 30
OUTREACH_COOLDOWN_DAYS = 30


def temporal_split(entity_input, feast_repo, cutoff_date, embargo_days=LABEL_HORIZON_DAYS):
    keys = ["emp_id", "event_timestamp"]
    spine = pd.read_parquet(entity_input, columns=[*keys, TARGET])
    store = FeatureStore(repo_path=str(feast_repo))
    # Bound the intermediate employee/date matches in Feast's file store.
    parts = []
    batch_size = 1500
    for start in range(0, len(spine), batch_size):
        part = store.get_historical_features(
            entity_df=spine.iloc[start : start + batch_size].reset_index(drop=True),
            features=[f"{view.name}:{name}" for name in FEATURES],
        ).to_df()
        parts.append(part)
        if start % 30000 == 0:
            print(f"Feast join: {start + len(part)}/{len(spine)}")
    data = pd.concat(parts, ignore_index=True)
    pd.testing.assert_frame_equal(
        spine.set_index(keys).sort_index(),
        data.set_index(keys)[[TARGET]].sort_index(),
        check_dtype=False,
        check_index_type=False,
    )
    if data["avg_daily_hours_7d"].isna().any():
        raise ValueError("Missing historical feature rows")
    cutoff = pd.Timestamp(cutoff_date, tz="UTC")
    train_end = cutoff - pd.Timedelta(days=embargo_days)
    train = data[data.event_timestamp < train_end]
    valid = data[data.event_timestamp >= cutoff]
    print(f"train < {train_end.date()} ({embargo_days}-day embargo), valid >= {cutoff.date()}")
    for name, split in [("train", train), ("validation", valid)]:
        print(name, len(split), "positives", split[TARGET].sum())
    return train, valid


def candidates():
    from lightgbm import LGBMClassifier

    return {
        "LogisticRegression": LogisticRegression(max_iter=500),
        "LightGBM": LGBMClassifier(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=150,
            random_state=42,
            n_jobs=2,
            verbosity=-1,
            importance_type="gain",
        ),
        "LightGBM_Calibrated": CalibratedClassifierCV(
            LGBMClassifier(
                n_estimators=120,
                learning_rate=0.04,
                max_depth=2,
                num_leaves=4,
                min_child_samples=400,
                reg_lambda=20.0,
                random_state=42,
                n_jobs=2,
                verbosity=-1,
            ),
            cv=3,
            method="sigmoid",
        ),
        "LogisticRegression_Contender": LogisticRegression(
            C=0.05,
            class_weight={0: 1.0, 1: 1.5},
            max_iter=500,
        ),
    }


def _feature_importance(fitted, transform, x_valid, y_valid):
    """Compute top-15 feature importances for linear, tree, or HistGB models."""
    feature_names = transform.get_feature_names_out()
    if hasattr(fitted, "coef_"):
        weights = np.abs(fitted.coef_[0])
        xlabel = "Absolute coefficient"
    elif hasattr(fitted, "feature_importances_"):
        weights = fitted.feature_importances_
        xlabel = "Split gain"
    else:
        sample_n = min(len(x_valid), 5000)
        x_t = transform.transform(x_valid.iloc[:sample_n])
        perm = permutation_importance(
            fitted,
            x_t,
            y_valid.iloc[:sample_n],
            scoring="roc_auc",
            n_repeats=3,
            random_state=42,
            n_jobs=2,
        )
        weights = np.maximum(perm.importances_mean, 0.0)
        xlabel = "Permutation ROC-AUC importance"
    return pd.Series(weights, index=feature_names).nlargest(15), xlabel


def outreach_metrics(validation: pd.DataFrame, predictions: np.ndarray) -> dict[str, float]:
    """Simulate contacts in date order and score each contact at the time it occurs."""
    alerts = validation.loc[np.asarray(predictions) == 1, ["emp_id", "event_timestamp", TARGET]]
    alerts = alerts.sort_values("event_timestamp")
    cooldown = pd.Timedelta(days=OUTREACH_COOLDOWN_DAYS)
    true_positives = 0
    contacts = 0
    for _, employee_alerts in alerts.groupby("emp_id", sort=False):
        next_contact_at = None
        for timestamp, outcome in employee_alerts[["event_timestamp", TARGET]].itertuples(
            index=False, name=None
        ):
            if next_contact_at is not None and timestamp < next_contact_at:
                continue
            contacts += 1
            true_positives += outcome == 1
            next_contact_at = timestamp + cooldown

    false_positives = contacts - true_positives
    return {
        "business_profit_eur": (
            true_positives * RETENTION_SAVINGS_EUR - false_positives * INTERVENTION_COST_EUR
        ),
        "outreach_tp": true_positives,
        "outreach_fp": false_positives,
    }


def observed_through(entity_input: Path) -> str | None:
    """Use the last observed T1 date in the course slice, never the shifted T2 copy."""
    manifest_path = entity_input.with_name("seed_manifest.json")
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["mode"] != "from_landing":
        return None
    splits = manifest["splits"]
    if Path(splits["T0"]["path"].replace("\\", "/")).name != entity_input.name:
        return None
    end = splits["T1"]["end"]
    return pd.Timestamp(end).date().isoformat() if end else None


def fully_observed_metrics(valid, predictions, probabilities, outcomes_through):
    """Check the same fitted model on rows with a complete 30-day outcome window."""
    last_day = pd.to_datetime(outcomes_through, utc=True) - pd.Timedelta(days=LABEL_HORIZON_DAYS)
    eligible = valid["event_timestamp"].dt.normalize().le(last_day).to_numpy()
    observed = valid.loc[eligible]
    metrics = {"fully_observed_rows": len(observed)}
    if observed.empty:
        return metrics
    labels = observed[TARGET]
    pred = predictions[eligible]
    scores = outreach_metrics(observed, pred)
    scores["f1"] = f1_score(labels, pred, zero_division=0)
    if labels.nunique() == 2:
        scores["roc_auc"] = roc_auc_score(labels, probabilities[eligible])
    metrics.update({f"fully_observed_{key}": value for key, value in scores.items()})
    return metrics


def experiment(name, estimator, train, valid, cutoff_date, outcomes_through=None):
    import matplotlib.pyplot as plt
    import mlflow
    from mlflow.models import infer_signature

    transform = ColumnTransformer(
        [
            (
                "numeric",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                COUNTS + NUMERIC,
            ),
            ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIES),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    model = make_pipeline(transform, FixedThresholdClassifier(estimator, threshold=THRESHOLD))
    x, y = valid[FEATURES], valid[TARGET]
    with mlflow.start_run(run_name=name) as run:
        model.fit(train[FEATURES], train[TARGET])
        proba = model.predict_proba(x)[:, 1]
        pred = model.predict(x)
        daily_tp = int(((pred == 1) & (y == 1)).sum())
        daily_fp = int(((pred == 1) & (y == 0)).sum())
        metrics = {
            "validation_rows": len(valid),
            "roc_auc": roc_auc_score(y, proba),
            "f1": f1_score(y, pred),
            "employee_day_profit_eur": (
                daily_tp * RETENTION_SAVINGS_EUR - daily_fp * INTERVENTION_COST_EUR
            ),
            **outreach_metrics(valid, pred),
        }
        if outcomes_through is not None:
            metrics.update(fully_observed_metrics(valid, pred, proba, outcomes_through))
            mlflow.log_param("outcomes_through", outcomes_through)
        print(name, metrics)
        mlflow.log_params(
            {
                **estimator.get_params(),
                "features": FEATURES,
                "cutoff_date": cutoff_date,
                "train_last_day": str(train.event_timestamp.max().date()),
                "threshold": THRESHOLD,
                "outreach_cooldown_days": OUTREACH_COOLDOWN_DAYS,
                "family": name,
            }
        )
        mlflow.log_metrics(metrics)
        fitted = model[-1].estimator_
        importance, xlabel = _feature_importance(fitted, transform, x, y)
        fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
        importance.sort_values().plot.barh(ax=ax, title=name, color="#247878")
        ax.set_xlabel(xlabel)
        mlflow.log_figure(fig, "feature_importance.png")
        plt.close(fig)
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            # Only load these pipelines from the project's trusted local registry.
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            signature=infer_signature(x, pred),
            pip_requirements=[
                f"{pkg}=={version(pkg)}"
                for pkg in ("scikit-learn", "lightgbm", "pandas", "numpy", "cloudpickle")
            ],
        )
        return {**metrics, "family": name, "uri": info.model_uri, "run_id": run.info.run_id}


def run(
    entity_input: Path,
    feast_repo: Path,
    experiment_name: str,
    model_name: str,
    champion_alias: str,
    cutoff_date: str,
    embargo_days: int = LABEL_HORIZON_DAYS,
) -> None:
    train, valid = temporal_split(entity_input, feast_repo, cutoff_date, embargo_days)
    import mlflow
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    mlflow.set_tracking_uri(Settings.from_env().mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)
    outcomes_through = observed_through(entity_input)
    results = [
        experiment(name, estimator, train, valid, cutoff_date, outcomes_through)
        for name, estimator in candidates().items()
    ]
    best = max(results, key=lambda row: row["business_profit_eur"])
    observed = [row for row in results if "fully_observed_business_profit_eur" in row]
    if observed:
        winner = max(observed, key=lambda row: row["fully_observed_business_profit_eur"])
        print(f"Full leader: {best['family']}. Fully observed leader: {winner['family']}")
    client = MlflowClient()
    try:
        current = client.get_model_version_by_alias(model_name, champion_alias)
    except MlflowException as exc:
        is_missing_alias = (
            exc.error_code == "INVALID_PARAMETER_VALUE" and "alias" in str(exc).lower()
        )
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST" and not is_missing_alias:
            raise
    else:
        incumbent = mlflow.sklearn.load_model(f"models:/{model_name}/{current.version}")
        incumbent_predictions = incumbent.predict(valid[FEATURES])
        previous = outreach_metrics(valid, incumbent_predictions)["business_profit_eur"]
        print(f"Incumbent v{current.version} outreach profit: EUR {previous:,.0f}")
        if best["business_profit_eur"] <= previous:
            print(f"Keeping version {current.version}")
            return
    version = mlflow.register_model(best["uri"], model_name)
    client.set_registered_model_alias(model_name, champion_alias, version.version)
    print(f"Promoted {best['family']} to {model_name}@{champion_alias} v{version.version}")


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(
        description="Train churn model via Feast & register @champion in MLflow."
    )
    parser.add_argument(
        "--entity-input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Path to labeled T0 entity dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=settings.feast_repo_path,
        help="Path to Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--experiment-name",
        default="corptech-employee-churn",
        help="MLflow experiment name (default: corptech-employee-churn).",
    )
    parser.add_argument(
        "--model-name",
        default=settings.mlflow_model_name,
        help=f"MLflow registered model name (default: {settings.mlflow_model_name}).",
    )
    parser.add_argument(
        "--champion-alias",
        default=settings.mlflow_champion_alias,
        help=f"MLflow alias for production model (default: {settings.mlflow_champion_alias}).",
    )
    parser.add_argument(
        "--cutoff-date",
        default="2026-05-15",
        help="Temporal train/validation cutoff date YYYY-MM-DD (default: 2026-05-15).",
    )
    parser.add_argument(
        "--embargo-days",
        type=int,
        default=LABEL_HORIZON_DAYS,
        help="Days dropped before the cutoff so train labels never peek into validation "
        f"(default: {LABEL_HORIZON_DAYS}, the label horizon).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        entity_input=args.entity_input,
        feast_repo=args.feast_repo,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        champion_alias=args.champion_alias,
        cutoff_date=args.cutoff_date,
        embargo_days=args.embargo_days,
    )
