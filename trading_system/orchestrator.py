"""Wires every layer into a single runnable pipeline:

DataGateway -> StateEngine -> FeatureEngine -> PricingEngine ->
OpportunityEngine -> PositionEngine -> RiskEngine -> ExecutionEngine ->
PersistenceStore

Driven by MockDataSource so the whole pipeline runs end-to-end without any
live credentials. Swap MockDataSource for a real DataSource implementation
to point this at live feeds -- no other layer needs to change.
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Optional

from trading_system.config import SystemConfig
from trading_system.data_gateway.gateway import DataGateway
from trading_system.data_gateway.mock_source import MockDataSource
from trading_system.execution_engine.execution import ExecutionEngine
from trading_system.feature_engine.features import FeatureEngine
from trading_system.models import Asset, Market, MarketSide, MarketStatus, OrderBookSnapshot, PositionDecisionKind, PriceTick, Trade
from trading_system.opportunity_engine.opportunities import OpportunityEngine
from trading_system.persistence.store import PersistenceStore
from trading_system.position_engine.positions import PositionEngine
from trading_system.pricing_engine.pricing import PricingEngine
from trading_system.risk_engine.risk import RiskEngine
from trading_system.state_engine.state import MarketView, StateEngine


class Orchestrator:
    def __init__(self, config: SystemConfig, data_dir: str | Path, *, seed: Optional[int] = None):
        self.config = config
        source = MockDataSource(seed=seed, market_duration=timedelta(seconds=config.market_duration_s))
        self.gateway = DataGateway(source, stale_data_max_age=timedelta(seconds=config.risk.stale_data_max_age_s))
        self.state = StateEngine(config)
        self.feature_engine = FeatureEngine(config.features)
        self.pricing_engine = PricingEngine(config.pricing, market_duration_s=config.market_duration_s)
        self.opportunity_engine = OpportunityEngine(config.opportunity, config.fees)
        self.position_engine = PositionEngine()
        self.risk_engine = RiskEngine(config.risk, config.starting_collateral)
        self.execution_engine = ExecutionEngine(config.execution, config.fees)
        self.persistence = PersistenceStore(data_dir)
        self._stream = self.gateway.stream()
        self.fill_edges: list[float] = []  # edge captured per fill -- the validation metric, not win rate

    def _dispatch(self, event) -> None:
        if isinstance(event, PriceTick):
            self.state.on_price_tick(event)
        elif isinstance(event, OrderBookSnapshot):
            self.state.on_order_book(event)
        elif isinstance(event, Trade):
            self.state.on_trade(event)
        elif isinstance(event, Market):
            self.state.on_market_event(event)
            if event.status == MarketStatus.RESOLVED:
                self.persistence.record_event("market_resolved", {"market_id": event.market_id, "asset": event.asset.value})

    def _run_decision_cycle(self) -> None:
        views = self.state.active_market_views()
        by_asset: dict[Asset, dict[MarketSide, MarketView]] = {}
        for view in views:
            by_asset.setdefault(view.market.asset, {})[view.market.side] = view

        feature_map = self.feature_engine.compute_all(views)

        for asset, sides in by_asset.items():
            up_view, down_view = sides.get(MarketSide.UP), sides.get(MarketSide.DOWN)
            if up_view is None or down_view is None:
                continue
            f_up = feature_map.get(up_view.market.market_id)
            f_down = feature_map.get(down_view.market.market_id)
            if f_up is None or f_down is None:
                continue

            fv_up = self.pricing_engine.price(f_up)
            fv_down = self.pricing_engine.price(f_down)
            opportunities = self.opportunity_engine.find_all(up_view, down_view, fv_up, fv_down, f_up, f_down)
            decision = self.position_engine.decide(asset, opportunities, up_view, down_view)
            risk_decision = self.risk_engine.evaluate(decision, self.state, self.gateway)
            self.persistence.record_decision(decision, risk_decision, opportunities)

            if risk_decision.approved and decision.kind != PositionDecisionKind.NO_TRADE:
                result = self.execution_engine.execute(decision, risk_decision, self.state)
                self.persistence.record_execution(result)
                self.fill_edges.extend(result.fill_edges.values())

    def run(self, ticks: int) -> None:
        """Consume events until `ticks` simulated-clock seconds have elapsed,
        running one full decision cycle at each tick boundary."""
        current_ts = None
        ticks_done = 0
        for event in self._stream:
            ts = getattr(event, "timestamp", None)
            if ts is not None:
                if current_ts is None:
                    current_ts = ts
                elif ts != current_ts:
                    self._run_decision_cycle()
                    ticks_done += 1
                    current_ts = ts
                    if ticks_done >= ticks:
                        break
            self._dispatch(event)
        self.persistence.record_pnl(self.state)

    @property
    def mean_edge_captured(self) -> Optional[float]:
        """Mean (fair value at entry - price paid) across every fill whose
        leg had a win_probability. This is the metric that should validate
        the strategy -- win rate on a binary is confounded by strike
        distance, so a positive mean here over a few hundred fills is what
        actually matters, not a win percentage."""
        if not self.fill_edges:
            return None
        return sum(self.fill_edges) / len(self.fill_edges)
