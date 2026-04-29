#!/bin/bash
set -euo pipefail

if [ "${CLAUDE_CODE_REMOTE:-}" != "true" ]; then
  exit 0
fi

pip install --quiet --upgrade setuptools

pip install --quiet \
  tensorflow \
  yfinance \
  pandas \
  scikit-learn \
  matplotlib \
  ta \
  numpy \
  joblib
