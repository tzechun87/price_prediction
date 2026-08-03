"""Persistence & Monitoring: append-only JSONL logs for every decision,
order, fill, PnL snapshot, and alert the system produces, plus a replay
generator so a run can be reconstructed step-by-step after the fact.

Each event kind gets its own file so a monitoring tail (`tail -f fills.jsonl`)
or a downstream log shipper can consume them independently.
"""
from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Iterator

from trading_system.execution_engine.execution import ExecutionResult
from trading_system.models import Opportunity, PositionDecision, RiskDecision
from trading_system.state_engine.state import StateEngine


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, datetime):
        return obj.isoformat()
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    raise TypeError(f"object of type {type(obj)} is not JSON serializable")


class PersistenceStore:
    def __init__(self, data_dir: str | Path):
        self._dir = Path(data_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._files = {
            "events": self._dir / "events.jsonl",
            "decisions": self._dir / "decisions.jsonl",
            "orders": self._dir / "orders.jsonl",
            "fills": self._dir / "fills.jsonl",
            "pnl": self._dir / "pnl.jsonl",
            "alerts": self._dir / "alerts.jsonl",
        }

    def _append(self, stream: str, record: dict) -> None:
        record.setdefault("logged_at", datetime.utcnow().isoformat())
        with open(self._files[stream], "a") as f:
            f.write(json.dumps(record, default=_json_default))
            f.write("\n")

    def record_event(self, kind: str, payload: dict) -> None:
        self._append("events", {"kind": kind, "payload": payload})

    def record_decision(self, decision: PositionDecision, risk_decision: RiskDecision, opportunities: list[Opportunity]) -> None:
        self._append(
            "decisions",
            {
                "decision": asdict(decision),
                "risk_decision": asdict(risk_decision),
                "opportunities": [asdict(o) for o in opportunities],
            },
        )

    def record_execution(self, result: ExecutionResult) -> None:
        for order in result.orders:
            self._append("orders", asdict(order))
        for fill in result.fills:
            record = asdict(fill)
            edge_captured = result.fill_edges.get(fill.fill_id)
            if edge_captured is not None:
                record["edge_captured"] = edge_captured
            self._append("fills", record)
        if result.recovered or result.notes != "ok":
            self.record_alert("warning" if result.recovered else "info", result.notes, {"n_fills": len(result.fills)})

    def record_pnl(self, state: StateEngine) -> None:
        unrealized = 0.0
        for market_id, position in state.positions.items():
            if position.size:
                unrealized += position.size * position.avg_price
        self._append(
            "pnl",
            {
                "realized_pnl": state.realized_pnl,
                "available_collateral": state.available_collateral,
                "open_notional": unrealized,
                "n_open_positions": sum(1 for p in state.positions.values() if p.size != 0),
            },
        )

    def record_alert(self, level: str, message: str, context: dict | None = None) -> None:
        self._append("alerts", {"level": level, "message": message, "context": context or {}})

    def replay(self, stream: str) -> Iterator[dict]:
        path = self._files[stream]
        if not path.exists():
            return
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
