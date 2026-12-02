"""Unit tests for the Redis Lua online feature store using fakeredis."""

from __future__ import annotations

import math

import fakeredis.aioredis
import pytest

from tollgate.features.online import OnlineFeatureStore


async def test_online_store_windows_novelty_and_geo() -> None:
    redis = fakeredis.aioredis.FakeRedis()
    store = OnlineFeatureStore(redis, idem_ttl_s=60, inflight_wait_ms=20)
    base = 1_700_000_000

    # 1. First transaction on card_1 at base+49
    res1 = await store.fetch_and_update(
        transaction_id="tx_001",
        event_ts=base + 49,
        card_id="card_1",
        merchant_id="m_1",
        amount=10.0,
        mcc="5411",
        channel="pos",
        lat=40.0,
        lon=-3.0,
    )
    assert res1.status == "new"
    assert res1.features["card_count_60s"] == 1.0
    assert res1.features["card_sum_60s"] == pytest.approx(10.0)
    assert res1.features["card_max_60s"] == pytest.approx(10.0)
    assert res1.features["is_new_merchant"] == 1.0
    assert math.isnan(res1.features["seconds_since_last_tx"])
    await store.cache_response("tx_001", '{"decision":"approve"}')

    # 2. Second transaction at base+105 on new merchant m_2
    res2 = await store.fetch_and_update(
        transaction_id="tx_002",
        event_ts=base + 105,
        card_id="card_1",
        merchant_id="m_2",
        amount=25.0,
        mcc="5812",
        channel="ecommerce",
        lat=40.1,
        lon=-3.0,
    )
    assert res2.status == "new"
    assert res2.features["card_count_60s"] == 1.0  # base+49 is bucket 4, excluded at bucket 10
    assert res2.features["card_count_300s"] == 2.0
    assert res2.features["card_sum_300s"] == pytest.approx(35.0)
    assert res2.features["card_max_300s"] == pytest.approx(25.0)
    assert res2.features["is_new_merchant"] == 1.0
    assert res2.features["seconds_since_last_tx"] == 56.0
    assert res2.features["km_from_last_tx"] > 10.0

    # 3. Third transaction back at m_1 -> is_new_merchant == 0.0
    res3 = await store.fetch_and_update(
        transaction_id="tx_003",
        event_ts=base + 110,
        card_id="card_1",
        merchant_id="m_1",
        amount=15.0,
        mcc="5411",
        channel="pos",
        lat=40.1,
        lon=-3.0,
    )
    assert res3.features["is_new_merchant"] == 0.0
    assert res3.features["card_count_60s"] == 2.0
    assert res3.features["card_sum_60s"] == pytest.approx(40.0)
    await redis.aclose()


async def test_online_store_idempotency_cached_and_inflight() -> None:
    redis = fakeredis.aioredis.FakeRedis()
    store = OnlineFeatureStore(redis, idem_ttl_s=60, inflight_wait_ms=10)
    base = 1_700_000_000

    # First call acquires inflight lock
    r_new = await store.fetch_and_update(
        transaction_id="tx_dup",
        event_ts=base,
        card_id="card_9",
        merchant_id="m_1",
        amount=50.0,
        mcc="5411",
        channel="pos",
        lat=40.0,
        lon=-3.0,
    )
    assert r_new.status == "new"

    # Before cache_response, duplicate sees inflight and never double-counts
    r_inflight = await store.fetch_and_update(
        transaction_id="tx_dup",
        event_ts=base,
        card_id="card_9",
        merchant_id="m_1",
        amount=50.0,
        mcc="5411",
        channel="pos",
        lat=40.0,
        lon=-3.0,
    )
    assert r_inflight.status == "inflight"
    assert await store.wait_for_cached("tx_dup") is None

    # After cache_response, retry returns cached payload directly
    await store.cache_response("tx_dup", '{"decision":"approve","tx":"tx_dup"}')
    r_cached = await store.fetch_and_update(
        transaction_id="tx_dup",
        event_ts=base,
        card_id="card_9",
        merchant_id="m_1",
        amount=50.0,
        mcc="5411",
        channel="pos",
        lat=40.0,
        lon=-3.0,
    )
    assert r_cached.status == "cached"
    assert r_cached.cached_payload == '{"decision":"approve","tx":"tx_dup"}'

    # Verify next distinct transaction sees count=2, NOT 4
    r_next = await store.fetch_and_update(
        transaction_id="tx_after",
        event_ts=base + 5,
        card_id="card_9",
        merchant_id="m_1",
        amount=10.0,
        mcc="5411",
        channel="pos",
        lat=40.0,
        lon=-3.0,
    )
    assert r_next.features["card_count_60s"] == 2.0
    assert r_next.features["card_sum_60s"] == pytest.approx(60.0)
    await redis.aclose()
