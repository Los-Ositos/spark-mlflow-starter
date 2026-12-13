"""Build the offline employee table, then verify Feast historical and online reads."""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

import boto3
import pandas as pd
from feast import FeatureStore
from pyspark.sql import functions as F

from feature_repo.features import (
    FEATURES,
    OFFLINE_FEATURES_URI,
    S3_ENDPOINT_URL,
    definitions,
    employee,
    rolling_features,
)
from src.common.spark_session import get_spark_session

KEY = ["emp_id", "event_timestamp"]
ROLLING = [
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "overtime_days_7d",
    "weekend_work_days_30d",
    "avg_billable_ratio_30d",
]


def run(
    input_path: Path,
    output_uri: str = OFFLINE_FEATURES_URI,
    feast_repo: Path = Path("feature_repo"),
    skip_materialize: bool = False,
    verify_sample_size: int = 5000,
) -> None:
    spark = get_spark_session(
        "employee-features",
        extra_conf={"spark.sql.parquet.outputTimestampType": "TIMESTAMP_MICROS"},
    )
    try:
        table = rolling_features(spark.read.parquet(str(input_path))).select(
            "emp_id", "event_timestamp", *FEATURES, F.current_timestamp().alias("created_timestamp")
        )
        with TemporaryDirectory() as tmp:
            # Feast's file source reads one object, whereas Spark writes a directory.
            table.coalesce(1).write.parquet(f"{tmp}/features")
            part = next(Path(tmp).glob("features/part-*.parquet"))
            checks = pd.read_parquet(part, columns=[*KEY, *ROLLING])
            dest = urlparse(output_uri)
            if dest.scheme != "s3":
                raise ValueError("Expected an s3:// output URI")
            boto3.client("s3", endpoint_url=S3_ENDPOINT_URL).upload_file(
                str(part), dest.netloc, dest.path.lstrip("/")
            )
            print(f"Wrote {len(checks)} rows to {output_uri}")
    finally:
        spark.stop()
    if skip_materialize:
        return

    sync(feast_repo, output_uri, checks, verify_sample_size)


def sync(feast_repo, output_uri, checks, verify_sample_size=5000):
    store = FeatureStore(repo_path=str(feast_repo))
    source, view = definitions(output_uri)
    store.apply([employee, source, view])
    dates = checks.event_timestamp
    store.materialize(
        start_date=dates.min().to_pydatetime(),
        end_date=dates.max().to_pydatetime() + timedelta(seconds=1),
        feature_views=[view.name],
    )
    key = ["emp_id", "event_timestamp"]
    sample = checks.sort_values(key).iloc[[0, 6, 30, -1]][[*key, "avg_daily_hours_7d"]]
    refs = [f"{view.name}:avg_daily_hours_7d"]
    historical = store.get_historical_features(entity_df=sample[key].copy(), features=refs).to_df()
    pd.testing.assert_frame_equal(
        historical.set_index(key).sort_index(),
        sample.set_index(key).sort_index(),
        check_dtype=False,
        check_index_type=False,
        check_exact=False,
    )
    latest = checks.loc[dates == dates.max()].sort_values("emp_id").iloc[0]
    online = store.get_online_features(
        features=refs, entity_rows=[{"emp_id": latest.emp_id}]
    ).to_dict()
    if online["avg_daily_hours_7d"][0] != latest.avg_daily_hours_7d:
        raise ValueError("Redis value differs from latest offline feature")
    print("Historical sample matches Spark. Latest Redis values:", online)

    rolling_refs = [f"{view.name}:{name}" for name in ROLLING]
    verify_offline_table(checks)
    verify_historical(store, checks, rolling_refs, verify_sample_size)
    verify_no_future_leakage(store, checks, rolling_refs, verify_sample_size)


def _utc(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalise event_timestamp so Feast output and the Parquet table can be merged."""
    out = frame.copy()
    stamps = pd.to_datetime(out["event_timestamp"], utc=True)
    out["event_timestamp"] = stamps.astype("datetime64[ns, UTC]")
    return out


def _sample(checks: pd.DataFrame, size: int, seed: int = 42) -> pd.DataFrame:
    """Random entity rows; size <= 0 or >= len(checks) means the whole table."""
    if 0 < size < len(checks):
        return checks.sample(n=size, random_state=seed)
    return checks


def verify_offline_table(checks: pd.DataFrame) -> None:
    """Checkpoint 3: one row per employee-day and no missing rolling features."""
    duplicates = int(checks.duplicated(KEY).sum())
    if duplicates:
        raise ValueError(f"{duplicates} duplicate (emp_id, event_timestamp) rows")
    nulls = checks[ROLLING].isna().sum()
    if nulls.any():
        raise ValueError(f"Null rolling features: {nulls[nulls > 0].to_dict()}")
    print(f"Offline table OK: {len(checks)} unique employee-days, no null rolling features")


def verify_historical(store, checks: pd.DataFrame, refs: list[str], size: int) -> None:
    """Checkpoint 3: the point-in-time join keeps every entity row and returns its values."""
    expected = _utc(_sample(checks, size))
    entity_df = expected[KEY].reset_index(drop=True)
    joined = _utc(store.get_historical_features(entity_df=entity_df, features=refs).to_df())
    if len(joined) != len(entity_df):
        raise ValueError(f"Historical join returned {len(joined)} rows for {len(entity_df)}")
    if joined[ROLLING].isna().any().any():
        raise ValueError("Historical join returned null rolling features")
    merged = expected.merge(joined, on=KEY, suffixes=("_spark", "_feast"))
    for name in ROLLING:
        diff = (merged[f"{name}_spark"] - merged[f"{name}_feast"]).abs().max()
        if not diff < 1e-9:
            raise ValueError(f"{name} differs between Spark and Feast by {diff}")
    print(f"Historical join OK: {len(joined)} rows, values match Spark")


def verify_no_future_leakage(store, checks: pd.DataFrame, refs: list[str], size: int) -> None:
    """Ask Feast one second before each snapshot: it must answer with the previous day.

    The snapshot itself lies in the future at that moment, so returning its values
    would mean a training row could see data that did not exist yet.
    """
    table = _utc(checks).sort_values(KEY)
    previous = table.groupby("emp_id")[ROLLING].shift(1)
    table = table.join(previous.add_prefix("prev_"))
    sample = _sample(table, size)
    sample = sample[sample[f"prev_{ROLLING[0]}"].notna()]

    earlier = sample[KEY].assign(event_timestamp=sample["event_timestamp"] - timedelta(seconds=1))
    answered = _utc(
        store.get_historical_features(
            entity_df=earlier.reset_index(drop=True), features=refs
        ).to_df()
    )
    answered["event_timestamp"] = answered["event_timestamp"] + timedelta(seconds=1)
    merged = sample.merge(answered, on=KEY, suffixes=("", "_feast"))
    if len(merged) != len(sample):
        raise ValueError("Leakage check lost entity rows in the historical join")
    leaked = 0
    for name in ROLLING:
        leaked += int(((merged[f"prev_{name}"] - merged[f"{name}_feast"]).abs() > 1e-9).sum())
    if leaked:
        raise ValueError(f"Future leakage: {leaked} values came from the same-day snapshot")
    print(f"No future leakage: {len(merged)} rows at t-1s got the previous day's features")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build employee churn features and sync Feast.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Input raw Parquet dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--output-uri",
        default=OFFLINE_FEATURES_URI,
        help=f"Target MinIO S3 URI for offline features (default: {OFFLINE_FEATURES_URI}).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=Path("feature_repo"),
        help="Path to the Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--skip-materialize",
        action="store_true",
        help="Skip Feast apply/materialize step after writing offline features.",
    )
    parser.add_argument(
        "--verify-sample-size",
        type=int,
        default=5000,
        help="Entity rows for historical and leakage checks (0 = all, 211,051 for T0).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_uri=args.output_uri,
        feast_repo=args.feast_repo,
        skip_materialize=args.skip_materialize,
        verify_sample_size=args.verify_sample_size,
    )
