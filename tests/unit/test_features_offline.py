"""Unit tests for declarative feature specs and point-in-time offline builder."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from tollgate.features.derived import (
    compute_derived_history_features,
    compute_request_only_features,
)
from tollgate.features.offline import build_offline_features
from tollgate.features.specs import FEATURES_FULL, FEATURES_LITE, load_feature_specs


def test_feature_specs_order_and_counts() -> None:
    spec = load_feature_specs()
    win_names = spec.window_feature_names()
    assert len(win_names) == 15
    assert win_names[:3] == ["card_count_60s", "card_sum_60s", "card_max_60s"]
    assert len(FEATURES_LITE) == 6
    assert len(FEATURES_FULL) == 26
    assert spec.max_window_seconds() == 2_592_000


def test_offline_bucket_edges_ties_and_first_event() -> None:
    # Base epoch 1_700_000_000 (divisible by 100 -> bucket boundary clean)
    base = 1_700_000_000
    rows = [
        # Card 1 events:
        # 1) t = base + 49 (bucket 4 for bs=10) -> outside 60s window at t=base+105 (buckets 5..10)
        {
            "transaction_id": "tx_001",
            "event_time": datetime.fromtimestamp(base + 49, tz=UTC),
            "card_id": "card_1",
            "customer_id": "cust_1",
            "merchant_id": "m_1",
            "mcc": "5411",
            "amount": 10.0,
            "currency": "EUR",
            "channel": "pos",
            "lat": 40.0,
            "lon": -3.0,
            "device_id": None,
            "source_dataset": "test",
        },
        # 2) t = base + 50 (bucket 5 for bs=10) -> inside 60s window at t=base+105
        {
            "transaction_id": "tx_002",
            "event_time": datetime.fromtimestamp(base + 50, tz=UTC),
            "card_id": "card_1",
            "customer_id": "cust_1",
            "merchant_id": "m_2",
            "mcc": "5812",
            "amount": 25.0,
            "currency": "EUR",
            "channel": "ecommerce",
            "lat": 40.1,
            "lon": -3.0,
            "device_id": "dev_1",
            "source_dataset": "test",
        },
        # 3 & 4) Two tied events at t = base + 105 (bucket 10), tie-broken by transaction_id
        {
            "transaction_id": "tx_004",
            "event_time": datetime.fromtimestamp(base + 105, tz=UTC),
            "card_id": "card_1",
            "customer_id": "cust_1",
            "merchant_id": "m_1",
            "mcc": "5411",
            "amount": 40.0,
            "currency": "EUR",
            "channel": "pos",
            "lat": 40.2,
            "lon": -3.0,
            "device_id": None,
            "source_dataset": "test",
        },
        {
            "transaction_id": "tx_003",
            "event_time": datetime.fromtimestamp(base + 105, tz=UTC),
            "card_id": "card_1",
            "customer_id": "cust_1",
            "merchant_id": "m_1",
            "mcc": "5411",
            "amount": 15.0,
            "currency": "EUR",
            "channel": "pos",
            "lat": 40.1,
            "lon": -3.0,
            "device_id": None,
            "source_dataset": "test",
        },
        # Card 2 at same merchant m_1 at t = base + 105 -> tests merchant signals [t-600, t)
        {
            "transaction_id": "tx_005",
            "event_time": datetime.fromtimestamp(base + 105, tz=UTC),
            "card_id": "card_2",
            "customer_id": "cust_2",
            "merchant_id": "m_1",
            "mcc": "5411",
            "amount": 5.0,
            "currency": "EUR",
            "channel": "pos",
            "lat": 40.1,
            "lon": -3.0,
            "device_id": None,
            "source_dataset": "test",
        },
    ]
    df = pd.DataFrame(rows)
    out = build_offline_features(df)

    # Sorted globally by (event_ts, transaction_id)
    assert list(out["transaction_id"]) == ["tx_001", "tx_002", "tx_003", "tx_004", "tx_005"]

    r1 = out.iloc[0]
    assert r1["card_count_60s"] == 1.0
    assert r1["card_sum_60s"] == 10.0
    assert r1["card_max_60s"] == 10.0
    assert r1["is_new_merchant"] == 1.0
    assert r1["amount_to_card_avg_30d"] == 1.0
    assert math.isnan(r1["seconds_since_last_tx"])
    assert math.isnan(r1["km_from_last_tx"])
    assert math.isnan(r1["speed_kmh_from_last_tx"])

    # tx_003 at base+105: includes tx_002 (base+50) and tx_003; excludes tx_001 & tx_004
    r3 = out.iloc[2]
    assert r3["card_count_60s"] == 2.0
    assert r3["card_sum_60s"] == pytest.approx(40.0)
    assert r3["card_max_60s"] == 25.0
    assert r3["card_count_300s"] == 3.0
    assert r3["card_sum_300s"] == pytest.approx(50.0)
    assert r3["is_new_merchant"] == 0.0  # visited m_1 in tx_001
    assert r3["seconds_since_last_tx"] == 55.0

    # tx_004 at base+105: includes tx_002, tx_003, tx_004 in 60s window
    r4 = out.iloc[3]
    assert r4["card_count_60s"] == 3.0
    assert r4["card_sum_60s"] == pytest.approx(80.0)
    assert r4["card_max_60s"] == 40.0
    assert r4["seconds_since_last_tx"] == 0.0
    assert r4["speed_kmh_from_last_tx"] == pytest.approx(r4["km_from_last_tx"] * 3600.0)

    # Check scalar derived parity against vectorized row r3
    req_scalar = compute_request_only_features(
        amount=15.0, event_ts=base + 105, channel="pos", mcc="5411"
    )
    drv_scalar = compute_derived_history_features(
        amount=15.0,
        sum_30d=float(r3["card_sum_2592000s"]),
        count_30d=float(r3["card_count_2592000s"]),
        is_new_merchant=False,
        event_ts=base + 105,
        lat=40.1,
        lon=-3.0,
        prev_ts=base + 50,
        prev_lat=40.1,
        prev_lon=-3.0,
    )
    for k, v in {**req_scalar, **drv_scalar}.items():
        if math.isnan(v):
            assert math.isnan(float(r3[k]))
        else:
            assert float(r3[k]) == pytest.approx(v, rel=1e-9)

    # Merchant signals at m_1 at t = base + 105: only tx_001 (base + 49) is strictly < t
    assert r3["merchant_tx_count_10m"] == 1.0
    assert r3["merchant_distinct_cards_10m"] == 1.0
    r5 = out.iloc[4]
    assert r5["merchant_tx_count_10m"] == 1.0
    assert r5["merchant_distinct_cards_10m"] == 1.0
    assert np.isfinite(r5[FEATURES_LITE].to_numpy(dtype=np.float64)).all()
