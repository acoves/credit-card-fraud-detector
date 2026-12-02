"""Delayed chargeback label generation."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from tollgate.config import DelayModelConfig
from tollgate.schema import LABELS_ARROW_SCHEMA


def generate_chargeback_labels(
    transaction_ids: NDArray[np.str_],
    event_ts: NDArray[np.int64],
    is_fraud: NDArray[np.bool_],
    delay_cfg: DelayModelConfig,
    rng: np.random.Generator,
) -> pa.Table:
    """Generate chargeback labels exclusively for fraudulent transactions with log-normal delay.

    Legitimate transactions receive no chargeback record; maturity is evaluated offline
    against `dispute_window_days`.
    """
    fraud_idx = np.flatnonzero(is_fraud)
    n_fraud = len(fraud_idx)
    if n_fraud == 0:
        return pa.Table.from_pylist([], schema=LABELS_ARROW_SCHEMA)

    raw_days = np.exp(
        rng.normal(loc=np.log(delay_cfg.median_days), scale=delay_cfg.sigma, size=n_fraud)
    )
    clipped_days = np.clip(raw_days, 1.0, float(delay_cfg.dispute_window_days))
    max_sec = delay_cfg.dispute_window_days * 86400
    delay_secs = np.clip(np.round(clipped_days * 86400).astype(np.int64), 1, max_sec)
    label_ts = event_ts[fraud_idx] + delay_secs

    return pa.table(
        {
            "transaction_id": pa.array(transaction_ids[fraud_idx].tolist(), type=pa.string()),
            "is_fraud": pa.array([True] * n_fraud, type=pa.bool_()),
            "label_time": pa.array(label_ts, type=pa.timestamp("s", tz="UTC")),
            "label_source": pa.array(["chargeback"] * n_fraud, type=pa.string()),
        },
        schema=LABELS_ARROW_SCHEMA,
    )
