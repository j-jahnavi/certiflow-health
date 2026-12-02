"""Structured telemetry metrics for hallucination catches and pipeline SLAs (NFR-3)."""

from __future__ import annotations

import logging
from collections import Counter
from threading import Lock

from certiflow.models import HallucinationCategory, HallucinationEvent

logger = logging.getLogger("certiflow.telemetry")


class TelemetryCollector:
    """Thread-safe structured telemetry collector tracking hallucination reduction & latencies."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._counters: Counter[str] = Counter()
        self._events: list[HallucinationEvent] = []
        self._latencies_ms: list[float] = []

    def record_hallucination(self, event: HallucinationEvent) -> None:
        with self._lock:
            self._counters[f"hallucination.{event.category.value}"] += 1
            self._counters["hallucination.total"] += 1
            self._events.append(event)
        logger.warning(
            "hallucination_caught category=%s stage=%s detail=%s rejected=%s",
            event.category.value,
            event.stage,
            event.detail,
            event.rejected_value,
        )

    def increment(self, metric_name: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[metric_name] += amount

    def record_latency(self, latency_ms: float) -> None:
        with self._lock:
            self._latencies_ms.append(latency_ms)

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            snap = dict(self._counters)
            for cat in HallucinationCategory:
                snap.setdefault(f"hallucination.{cat.value}", 0)
            snap.setdefault("hallucination.total", 0)
            snap.setdefault("documents.processed", 0)
            snap.setdefault("documents.certified", 0)
            snap.setdefault("documents.needs_clinician_review", 0)
            snap.setdefault("validation.repair_attempts", 0)
            return snap

    def recent_events(self, limit: int = 100) -> list[HallucinationEvent]:
        with self._lock:
            return list(self._events[-limit:])

    def avg_latency_ms(self) -> float:
        with self._lock:
            if not self._latencies_ms:
                return 0.0
            return sum(self._latencies_ms) / len(self._latencies_ms)
