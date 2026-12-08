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

if [ ! -x ".venv/bin/python" ]; then
    echo "Creating the project environment..."
    $PY_CMD -m venv .venv
fi

project_python=".venv/bin/python"
if ! "$project_python" -c 'import pandas, numpy, pyarrow, sklearn, joblib, threadpoolctl, fastapi, uvicorn, python_multipart, lightgbm, xgboost' >/dev/null 2>&1; then
    echo "Installing project dependencies..."
    "$project_python" -m pip install -r requirements.txt
fi

exec "$project_python" main.py demo --open "$@"
