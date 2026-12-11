#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY_TORCH="${PY_TORCH:-/home/ubuntu/.conda/envs/quadrotor-clf-mppi/bin/python}"
PY_GZ="${PY_GZ:-/usr/bin/python3}"
PORT="${PORT:-5555}"

cd "$REPO_DIR"
if [ "${SKIP_GENESIS:-0}" != "1" ]; then
  PYTHONPATH=. "$PY_TORCH" deploy/gazebo/run_genesis_twin.py
fi

PYTHONPATH=. "$PY_TORCH" deploy/symval_runtime.py --serve --port "$PORT" --planner cem > /tmp/symval_srv.log 2>&1 &
SRV_PID=$!
trap 'kill "$SRV_PID" 2>/dev/null || true' EXIT

for i in $(seq 1 30); do
  if "$PY_GZ" -c "import socket; s=socket.create_connection(('127.0.0.1', int('$PORT')), 0.2); s.close()" 2>/dev/null; then
    break
  fi
  sleep 0.5
done
"$PY_GZ" deploy/gazebo/run_gazebo_closed_loop.py --port "$PORT"
