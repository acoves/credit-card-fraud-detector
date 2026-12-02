"""DuckDB-backed point-in-time dataset assembly with label maturity enforcement."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import pandas as pd

from tollgate.config import TrainingConfig


@dataclass(frozen=True)
class TemporalSplits:
    """Chronological train, calibration, and holdout test splits."""

    train: pd.DataFrame
    calibration: pd.DataFrame
    test: pd.DataFrame
    start_time: datetime


def load_matured_dataset(
    features_path: Path,
    labels_path: Path,
    *,
    as_of: datetime,
    dispute_window_days: int,
) -> pd.DataFrame:
    """Assemble labeled dataset via DuckDB strictly respecting label maturity at `as_of`.

    - Fraud (`target = 1`): transaction has a chargeback/review label with `label_time <= as_of`.
    - Legit (`target = 0`): no label by `as_of` AND `event_time + dispute_window_days <= as_of`.
    - Immature transactions with no label yet are excluded.
    """
    as_of_utc = as_of.astimezone(UTC) if as_of.tzinfo else as_of.replace(tzinfo=UTC)
    as_of_iso = as_of_utc.isoformat()

    con = duckdb.connect()
    try:
        query = f"""
        WITH dedup_labels AS (
            SELECT
                transaction_id,
                BOOL_OR(is_fraud) AS is_fraud,
                MIN(label_time) AS label_time
            FROM read_parquet('{labels_path.as_posix()}')
            WHERE label_time <= TIMESTAMPTZ '{as_of_iso}'
            GROUP BY transaction_id
        )
        SELECT
            f.*,
            CASE
                WHEN l.transaction_id IS NOT NULL THEN CAST(l.is_fraud AS INTEGER)
                WHEN f.event_time + INTERVAL '{int(dispute_window_days)} days'
                     <= TIMESTAMPTZ '{as_of_iso}' THEN 0
                ELSE NULL
            END AS target
        FROM read_parquet('{features_path.as_posix()}') f
        LEFT JOIN dedup_labels l
            ON f.transaction_id = l.transaction_id
        WHERE
            l.transaction_id IS NOT NULL
            OR f.event_time + INTERVAL '{int(dispute_window_days)} days'
               <= TIMESTAMPTZ '{as_of_iso}'
        ORDER BY f.event_time, f.transaction_id
        """
        return con.execute(query).df()
    finally:
        con.close()


def build_temporal_splits(
    features_path: Path,
    sim_dir: Path,
    cfg: TrainingConfig,
) -> TemporalSplits:
    """Build matured train/calibration splits and ground-truth test split via DuckDB."""
    labels_path = sim_dir / "labels.parquet"
    truth_path = sim_dir / "truth.parquet"

    con = duckdb.connect()
    try:
        min_ts = con.execute(
            f"SELECT MIN(event_time) FROM read_parquet('{features_path.as_posix()}')"
        ).fetchone()
        if min_ts is None or min_ts[0] is None:
            msg = f"Features table at {features_path} is empty."
            raise ValueError(msg)
        raw_start = min_ts[0]
        start_dt = (
            raw_start.astimezone(UTC)
            if isinstance(raw_start, datetime) and raw_start.tzinfo is not None
            else pd.Timestamp(raw_start, tz="UTC").to_pydatetime()
        ).replace(hour=0, minute=0, second=0, microsecond=0)
    finally:
        con.close()

    train_end_dt = start_dt + timedelta(days=cfg.train_end_day)
    cal_end_dt = start_dt + timedelta(days=cfg.cal_end_day)
    test_end_dt = start_dt + timedelta(days=cfg.test_end_day)

    # Assemble matured training + calibration rows as of simulation end (when both slices matured)
    matured_as_of = max(test_end_dt, cal_end_dt + timedelta(days=cfg.dispute_window_days))
    matured_df = load_matured_dataset(
        features_path,
        labels_path,
        as_of=matured_as_of,
        dispute_window_days=cfg.dispute_window_days,
    )
    matured_dt = pd.to_datetime(matured_df["event_time"], utc=True)
    train_df = matured_df[matured_dt < pd.Timestamp(train_end_dt)].reset_index(drop=True)
    cal_df = matured_df[
        (matured_dt >= pd.Timestamp(train_end_dt)) & (matured_dt < pd.Timestamp(cal_end_dt))
    ].reset_index(drop=True)

    # Test holdout evaluated with full ground-truth outcomes (post-maturity)
    con_test = duckdb.connect()
    try:
        test_query = f"""
        SELECT
            f.*,
            CAST(t.is_fraud AS INTEGER) AS target,
            t.scenario
        FROM read_parquet('{features_path.as_posix()}') f
        JOIN read_parquet('{truth_path.as_posix()}') t
            ON f.transaction_id = t.transaction_id
        WHERE f.event_time >= TIMESTAMPTZ '{cal_end_dt.isoformat()}'
          AND f.event_time < TIMESTAMPTZ '{test_end_dt.isoformat()}'
        ORDER BY f.event_time, f.transaction_id
        """
        test_df = con_test.execute(test_query).df()
    finally:
        con_test.close()

    return TemporalSplits(
        train=train_df,
        calibration=cal_df,
        test=test_df,
        start_time=start_dt,
    )
