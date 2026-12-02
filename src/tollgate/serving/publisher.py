"""Non-blocking Redpanda/Kafka scored_events publisher with disk outbox fallback."""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from typing import Any, Protocol

import orjson
from aiokafka import AIOKafkaProducer


class EventPublisher(Protocol):
    """Protocol for async scored_events publishing."""

    async def start(self) -> None:
        """Initialize underlying connections/background tasks."""

    async def close(self) -> None:
        """Flush buffered events and close resources."""

    def publish(self, event: dict[str, Any]) -> None:
        """Queue a scored event asynchronously without blocking the request path."""


class NullPublisher:
    """No-op publisher used when KAFKA_BOOTSTRAP is empty."""

    async def start(self) -> None:
        return None

    async def close(self) -> None:
        return None

    def publish(self, event: dict[str, Any]) -> None:
        return None


class KafkaEventPublisher:
    """Non-blocking aiokafka publisher with JSONL local outbox fallback and replay."""

    def __init__(
        self,
        bootstrap_servers: str,
        *,
        topic: str = "scored_events",
        outbox_dir: Path = Path("var/outbox"),
        queue_size: int = 10_000,
    ) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.outbox_dir = outbox_dir
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=queue_size)
        self._producer: AIOKafkaProducer | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._stopping = False

    def _outbox_file(self) -> Path:
        return self.outbox_dir / "scored_events.jsonl"

    def _append_outbox(self, event: dict[str, Any]) -> None:
        self.outbox_dir.mkdir(parents=True, exist_ok=True)
        line = orjson.dumps(event) + b"\n"
        with self._outbox_file().open("ab") as handle:
            handle.write(line)

    async def _send_one(self, event: dict[str, Any]) -> bool:
        if self._producer is None:
            return False
        key_raw = str(event.get("card_id", ""))
        key = key_raw.encode("utf-8") if key_raw else None
        payload = orjson.dumps(event)
        try:
            await self._producer.send_and_wait(self.topic, value=payload, key=key)
            return True
        except Exception:
            return False

    async def replay_outbox(self) -> int:
        """Replay buffered outbox events to Kafka; returns count replayed."""
        replayed = 0
        outbox_files = sorted(self.outbox_dir.glob("*.jsonl")) if self.outbox_dir.exists() else []
        for fpath in outbox_files:
            lines = fpath.read_bytes().splitlines()
            remaining: list[bytes] = []
            failed = False
            for idx, raw_line in enumerate(lines):
                if not raw_line.strip():
                    continue
                if failed:
                    remaining.append(raw_line)
                    continue
                event = orjson.loads(raw_line)
                if await self._send_one(event):
                    replayed += 1
                else:
                    failed = True
                    remaining.extend(lines[idx:])
                    break
            if remaining:
                fpath.write_bytes(b"\n".join(remaining) + b"\n")
            else:
                fpath.unlink(missing_ok=True)
        return replayed

    async def _drain_loop(self) -> None:
        while not self._stopping or not self._queue.empty():
            try:
                event = await asyncio.wait_for(self._queue.get(), timeout=0.5)
            except TimeoutError:
                await self.replay_outbox()
                continue
            ok = await self._send_one(event)
            if not ok:
                self._append_outbox(event)
            self._queue.task_done()

    async def start(self) -> None:
        """Start aiokafka producer (non-fatal if broker unreachable) and drain worker."""
        self._stopping = False
        producer = AIOKafkaProducer(bootstrap_servers=self.bootstrap_servers)
        try:
            await producer.start()
            self._producer = producer
        except Exception:
            self._producer = None
            with contextlib.suppress(Exception):
                await producer.stop()
        self._worker_task = asyncio.create_task(self._drain_loop())

    async def close(self) -> None:
        """Drain pending queued events to broker or outbox and stop producer."""
        self._stopping = True
        if self._worker_task is not None:
            await self._worker_task
        if self._producer is not None:
            with contextlib.suppress(Exception):
                await self._producer.stop()
            self._producer = None

    def publish(self, event: dict[str, Any]) -> None:
        """Queue event for async delivery; fall back to local outbox if queue is full."""
        try:
            self._queue.put_nowait(event)
        except asyncio.QueueFull:
            self._append_outbox(event)
