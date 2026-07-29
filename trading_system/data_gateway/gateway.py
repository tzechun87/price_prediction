"""Data Gateway: the protocol-level safety net sitting between raw
DataSource implementations (WebSocket clients, REST fallback) and the rest
of the system. Responsible for reconnection, deduplication, timestamp
validation, and stale-data detection -- concerns that apply regardless of
which concrete data source is plugged in.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Iterator, Optional

from trading_system.data_gateway.base import DataSource, GatewayEvent
from trading_system.models import Market, OrderBookSnapshot, PriceTick, Trade

logger = logging.getLogger(__name__)


@dataclass
class GatewayStats:
    events_received: int = 0
    duplicates_dropped: int = 0
    stale_dropped: int = 0
    invalid_timestamp_dropped: int = 0
    reconnects: int = 0
    last_event_at: Optional[datetime] = None


def _dedup_key(event: GatewayEvent) -> tuple:
    if isinstance(event, PriceTick):
        return ("tick", event.asset, event.timestamp)
    if isinstance(event, OrderBookSnapshot):
        return ("book", event.market_id, event.timestamp)
    if isinstance(event, Trade):
        return ("trade", event.market_id, event.timestamp, event.price, event.size, event.side)
    if isinstance(event, Market):
        return ("market", event.market_id, event.status)
    return ("unknown", repr(event))


class DataGateway:
    def __init__(
        self,
        source: DataSource,
        *,
        stale_data_max_age: timedelta = timedelta(seconds=5),
        max_reconnect_attempts: int = 5,
        reconnect_backoff_s: float = 0.5,
        dedup_window: int = 512,
    ):
        self._source = source
        self._stale_max_age = stale_data_max_age
        self._max_reconnect_attempts = max_reconnect_attempts
        self._reconnect_backoff_s = reconnect_backoff_s
        self._seen: "list[tuple]" = []
        self._seen_set: set = set()
        self._dedup_window = dedup_window
        self._last_seen_ts: Optional[datetime] = None
        self._last_received_wall: Optional[float] = None
        self.stats = GatewayStats()

    def _is_duplicate(self, key: tuple) -> bool:
        if key in self._seen_set:
            return True
        self._seen.append(key)
        self._seen_set.add(key)
        if len(self._seen) > self._dedup_window:
            oldest = self._seen.pop(0)
            self._seen_set.discard(oldest)
        return False

    def _event_timestamp(self, event: GatewayEvent) -> Optional[datetime]:
        if isinstance(event, (PriceTick, OrderBookSnapshot, Trade)):
            return event.timestamp
        return None

    def _validate_and_filter(self, event: GatewayEvent) -> Optional[GatewayEvent]:
        self.stats.events_received += 1
        self._last_received_wall = time.monotonic()

        ts = self._event_timestamp(event)
        if ts is not None:
            if self._last_seen_ts is not None and ts < self._last_seen_ts - timedelta(seconds=1):
                self.stats.invalid_timestamp_dropped += 1
                logger.warning("dropping out-of-order event: %s < %s", ts, self._last_seen_ts)
                return None
            # `ts` is the feed's own event-time clock (wall clock for a live
            # feed, virtual clock in simulation) so staleness is measured as
            # a gap relative to the previous event, not against the local
            # system clock.
            if self._last_seen_ts is not None and (ts - self._last_seen_ts) > self._stale_max_age:
                self.stats.stale_dropped += 1
                logger.warning("stale data gap detected: %s", ts - self._last_seen_ts)
            self._last_seen_ts = max(self._last_seen_ts or ts, ts)

        if self._is_duplicate(_dedup_key(event)):
            self.stats.duplicates_dropped += 1
            return None

        self.stats.last_event_at = ts
        return event

    def stream(self) -> Iterator[GatewayEvent]:
        attempts = 0
        while attempts <= self._max_reconnect_attempts:
            try:
                self._source.connect()
                attempts = 0  # reset backoff after a clean connect
                for raw_event in self._source.stream():
                    cleaned = self._validate_and_filter(raw_event)
                    if cleaned is not None:
                        yield cleaned
                return  # generator exhausted cleanly
            except Exception:
                attempts += 1
                self.stats.reconnects += 1
                logger.exception("data source failure, reconnect attempt %d/%d", attempts, self._max_reconnect_attempts)
                if attempts > self._max_reconnect_attempts:
                    raise
                time.sleep(self._reconnect_backoff_s * (2 ** (attempts - 1)))
            finally:
                self._source.close()

    def is_data_healthy(self, *, max_processing_gap_s: float = 2.0) -> bool:
        """True if the gateway is actively receiving events (used by the
        Risk Engine's data-health check). Measured against wall-clock time
        since the last processed event so it works the same whether the
        underlying feed timestamps are live or simulated."""
        if self._last_received_wall is None:
            return False
        return (time.monotonic() - self._last_received_wall) <= max_processing_gap_s
