#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

echo "======================================================"
echo "   LOGIWISE - Shipping Intelligence Platform"
echo "   Competition Presentation Runner"
echo "======================================================"

if command -v python3 >/dev/null 2>&1; then
    PY_CMD="python3"
elif command -v python >/dev/null 2>&1; then
    PY_CMD="python"
else
    echo "[ERROR] Python 3 was not found. Please install Python 3.10+."
    exit 1
fi

if [ ! -d ".venv" ]; then
    echo "[1/3] Creating virtual environment (.venv)..."
    $PY_CMD -m venv .venv
fi

source .venv/bin/activate
echo "[2/3] Checking dependencies..."
python -m pip install -r requirements.txt --quiet

echo "[3/3] Starting server on http://127.0.0.1:8000 ..."
(
    sleep 2
    if command -v xdg-open >/dev/null 2>&1; then
        xdg-open http://127.0.0.1:8000/judge
    elif command -v open >/dev/null 2>&1; then
        open http://127.0.0.1:8000/judge
    fi
) >/dev/null 2>&1 &

python main.py --host 127.0.0.1 --port 8000
