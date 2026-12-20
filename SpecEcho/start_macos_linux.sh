#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "=========================================="
echo "      SPECECHO 4.3.2 - LOCAL STARTUP"
echo "=========================================="
if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 is required. Install Python 3.10+ and retry."
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  echo "[SETUP] Creating virtual environment..."
  python3 -m venv .venv
fi
source .venv/bin/activate
echo "[SETUP] Checking / installing dependencies..."
python -m pip install -r requirements.txt
echo "[START] Launching SpecEcho at http://127.0.0.1:5000"
python app.py
