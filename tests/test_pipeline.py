"""End-to-end smoke test: run the full pipeline against MockDataSource and
verify it produces a coherent, persisted trading history without raising."""
import json

from trading_system.config import DEFAULT_CONFIG
from trading_system.models import PositionDecisionKind
from trading_system.orchestrator import Orchestrator


def test_pipeline_runs_and_persists(tmp_path):
    orchestrator = Orchestrator(DEFAULT_CONFIG, tmp_path, seed=42)
    orchestrator.run(ticks=300)

    state = orchestrator.state
    assert orchestrator.gateway.stats.events_received > 0
    assert len(state.markets) >= 6  # UP+DOWN for at least BTC/ETH/SOL
    assert len(state.fills) > 0
    assert state.available_collateral <= DEFAULT_CONFIG.starting_collateral

    decisions = list(orchestrator.persistence.replay("decisions"))
    assert decisions
    kinds = {d["decision"]["kind"] for d in decisions}
    assert kinds - {k.value for k in PositionDecisionKind} == set()

    fills = list(orchestrator.persistence.replay("fills"))
    assert len(fills) == len(state.fills)

    pnl_snapshots = list(orchestrator.persistence.replay("pnl"))
    assert len(pnl_snapshots) == 1
    assert pnl_snapshots[0]["available_collateral"] == state.available_collateral

    # every persisted record must round-trip through JSON cleanly
    for stream in ("events", "decisions", "orders", "fills", "pnl", "alerts"):
        for record in orchestrator.persistence.replay(stream):
            json.dumps(record)


def test_pipeline_can_resume_across_multiple_run_calls(tmp_path):
    orchestrator = Orchestrator(DEFAULT_CONFIG, tmp_path, seed=7)
    orchestrator.run(ticks=50)
    fills_after_first = len(orchestrator.state.fills)
    orchestrator.run(ticks=50)
    assert len(orchestrator.state.fills) >= fills_after_first


def test_risk_engine_never_exceeds_collateral(tmp_path):
    orchestrator = Orchestrator(DEFAULT_CONFIG, tmp_path, seed=11)
    orchestrator.run(ticks=500)
    assert orchestrator.state.available_collateral >= -1e-6
