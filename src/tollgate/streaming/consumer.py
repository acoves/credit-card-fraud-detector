"""Shared Kafka consumer helper for Tollgate stream workers."""

from __future__ import annotations

from typing import Any

import orjson
from aiokafka import AIOKafkaConsumer


def create_json_consumer(
    *,
    topic: str,
    bootstrap_servers: str,
    group_id: str,
    auto_offset_reset: str = "earliest",
) -> AIOKafkaConsumer:
    """Create an AIOKafkaConsumer decoding JSON payloads with orjson."""
    return AIOKafkaConsumer(
        topic,
        bootstrap_servers=bootstrap_servers,
        group_id=group_id,
        auto_offset_reset=auto_offset_reset,
        value_deserializer=lambda b: orjson.loads(b),
        enable_auto_commit=True,
    )


def decode_event(raw: Any) -> dict[str, Any]:
    """Ensure decoded Kafka message value is a dict."""
    if isinstance(raw, (bytes, bytearray, str)):
        data: dict[str, Any] = orjson.loads(raw)
        return data
    if isinstance(raw, dict):
        return raw
    msg = f"Unexpected event payload type: {type(raw)}"
    raise TypeError(msg)
