#!/bin/bash
set -euo pipefail

# Only run in remote Claude Code (web) sessions
if [ "${CLAUDE_CODE_REMOTE:-}" != "true" ]; then
  exit 0
fi

# Install lightweight deps needed for paper_trade.py and .env loading.
# The full ML stack (tensorflow, yfinance, etc.) is too heavy for a session hook;
# run `pip install -r requirements_polymarket.txt` manually when needed.
pip install --quiet --disable-pip-version-check \
  "requests>=2.31" \
  "python-dotenv>=1.0"
