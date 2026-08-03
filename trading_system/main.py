"""CLI entrypoint: run the full pipeline against the mock data source and
print a summary. No live credentials or network access required.

    python -m trading_system.main --ticks 300 --seed 7
"""
from __future__ import annotations

import argparse

from trading_system.config import DEFAULT_CONFIG
from trading_system.orchestrator import Orchestrator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", type=int, default=300, help="simulated seconds to run")
    parser.add_argument("--seed", type=int, default=None, help="RNG seed for the mock data source")
    parser.add_argument("--data-dir", default="./run_data", help="directory for persistence JSONL logs")
    args = parser.parse_args()

    orchestrator = Orchestrator(DEFAULT_CONFIG, args.data_dir, seed=args.seed)
    orchestrator.run(args.ticks)

    state = orchestrator.state
    print(f"ticks simulated:      {args.ticks}")
    print(f"events processed:     {orchestrator.gateway.stats.events_received}")
    print(f"duplicates dropped:   {orchestrator.gateway.stats.duplicates_dropped}")
    print(f"orders placed:        {len(state.orders)}")
    print(f"fills:                {len(state.fills)}")
    mean_edge = orchestrator.mean_edge_captured
    edge_str = f"{mean_edge:+.4f} (n={len(orchestrator.fill_edges)})" if mean_edge is not None else "n/a (no priced fills)"
    print(f"mean edge captured:   {edge_str}")
    print(f"realized pnl:         {state.realized_pnl:.2f}")
    print(f"available collateral: {state.available_collateral:.2f}")
    print(f"open positions:       {sum(1 for p in state.positions.values() if p.size != 0)}")
    print(f"kill switch engaged:  {orchestrator.risk_engine.kill_switch_engaged}")
    print(f"logs written to:      {args.data_dir}")


if __name__ == "__main__":
    main()
