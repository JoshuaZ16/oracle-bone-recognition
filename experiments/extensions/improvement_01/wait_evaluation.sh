#!/usr/bin/env bash
set -euo pipefail

recipe=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$recipe/../../.." && pwd)
out="$base/experiments/results/improvement_01"
python=${OBC_PYTHON:-/opt/obc-venv/bin/python}
while [[ ! -s "$out/queue.exit" ]]; do
    sleep 20
done
if [[ $(cat "$out/queue.exit") != 0 || ! -f "$out/TRAINING_COMPLETE.json" ]]; then
    printf 'Training queue failed or exited without seal; evaluation did not open test inputs.\n' >&2
    exit 1
fi
exec 9>"$out/queue.lock"
flock 9
export OBC_BASE="$base"
export OBC_RESULTS="$out"
export PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_HOME="$base/data/cache/torch"
export PYTHONPATH="$out/isolated/src"
cd "$out/isolated"
exec "$python" -u "$recipe/evaluate.py"
