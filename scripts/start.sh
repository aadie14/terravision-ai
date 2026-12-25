#!/usr/bin/env bash
# Start backend (:8000) and frontend (:5173) on macOS or Linux. Windows: scripts\start.ps1
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
[ -x "$PY" ] || { echo "Create .venv first (see README)"; exit 1; }
"$PY" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 &
BACK=$!
trap 'kill $BACK 2>/dev/null || true' EXIT
(cd frontend && npm run dev)
