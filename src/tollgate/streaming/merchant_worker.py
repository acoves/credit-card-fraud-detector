"""Event-time merchant stream worker with allowed-lateness watermarking."""

from __future__ import annotations

from typing import Any

import redis.asyncio as aioredis
from prometheus_client import start_http_server

from tollgate.serving.metrics import LATE_EVENTS_TOTAL
from tollgate.streaming.consumer import create_json_consumer, decode_event


class MerchantAggregator:
    """Maintains 10-minute merchant event-time windows in Redis with lateness watermark."""

    def __init__(
        self,
        redis_client: Any,
        *,
        window_s: int = 600,
        allowed_lateness_s: int = 120,
    ) -> None:
        self.redis = redis_client
        self.window_s = window_s
        self.allowed_lateness_s = allowed_lateness_s
        self.max_event_ts: int = 0

    async def process_event(self, event: dict[str, Any]) -> bool:
        """Process one scored event; returns True if accepted or False if skipped as late."""
        event_ts = int(event["event_ts"])
        watermark = self.max_event_ts - self.allowed_lateness_s
        if self.max_event_ts > 0 and event_ts < watermark:
            LATE_EVENTS_TOTAL.inc()
            return False

        if event_ts > self.max_event_ts:
            self.max_event_ts = event_ts

        merchant_id = str(event["merchant_id"])
        card_id = str(event.get("card_id") or "")
        tx_id = str(event["transaction_id"])

        zkey = f"mtx:{merchant_id}"
        mkey = f"mfeat:{merchant_id}"
        member = f"{tx_id}:{card_id}"

        await self.redis.zadd(zkey, {member: float(event_ts)})

        # Compute window count and distinct cards over [asof - window_s, asof]
        top = await self.redis.zrevrange(zkey, 0, 0, withscores=True)
        asof_ts = int(top[0][1]) if top else event_ts
        min_score = asof_ts - self.window_s

        # Trim stale events older than window + allowed_lateness
        trim_before = asof_ts - self.window_s - self.allowed_lateness_s - 1
        if trim_before > 0:
            await self.redis.zremrangebyscore(zkey, "-inf", trim_before)

        window_members = await self.redis.zrangebyscore(zkey, min_score, "+inf")
        distinct_cards: set[str] = set()
        for raw_m in window_members:
            m_str = raw_m.decode("utf-8") if isinstance(raw_m, bytes) else str(raw_m)
            parts = m_str.split(":", 1)
            if len(parts) == 2 and parts[1]:
                distinct_cards.add(parts[1])

        await self.redis.hset(
            mkey,
            mapping={
                "count": str(len(window_members)),
                "distinct": str(len(distinct_cards)),
                "asof": str(asof_ts),
            },
        )
        ttl = self.window_s + self.allowed_lateness_s + 60
        await self.redis.expire(zkey, ttl)
        await self.redis.expire(mkey, ttl)
        return True


async def run_merchant_worker(
    *,
    bootstrap_servers: str,
    redis_url: str,
    topic: str = "scored_events",
    group_id: str = "tollgate-merchant-worker",
    metrics_port: int | None = 9101,
) -> None:
    """Consume scored_events and maintain async merchant aggregates in Redis."""
    if metrics_port is not None:
        start_http_server(metrics_port)

    redis_client = aioredis.from_url(redis_url, decode_responses=False)
    aggregator = MerchantAggregator(redis_client)
    consumer = create_json_consumer(
        topic=topic,
        bootstrap_servers=bootstrap_servers,
        group_id=group_id,
    )
    await consumer.start()
    try:
        async for msg in consumer:
            await aggregator.process_event(decode_event(msg.value))
    finally:
        await consumer.stop()
        await redis_client.aclose()
