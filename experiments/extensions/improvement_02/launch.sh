#!/usr/bin/env bash
set -euo pipefail

recipe=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$recipe/../../.." && pwd)
out="$base/experiments/results/improvement_02"
python=${OBC_PYTHON:-/opt/obc-venv/bin/python}
mkdir -p "$out"
exec 9>"$out/queue.lock"
flock -n 9
export OBC_BASE="$base"
export PYTHONPATH="$base/src"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$out/matplotlib-cache"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_HOME="$base/data/cache/torch"
cd "$base"
exec "$python" -B -u "$recipe/run.py" execute
