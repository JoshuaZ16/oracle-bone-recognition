#!/usr/bin/env bash
set -euo pipefail

recipe=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$recipe/../../.." && pwd)
out="$base/experiments/results/improvement_01"
python=${OBC_PYTHON:-/opt/obc-venv/bin/python}
mkdir -p "$out"
exec 9>"$out/queue.lock"
flock -n 9
export PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_HOME="$base/data/cache/torch"
export OBC_BASE="$base"
export OBC_RESULTS="$out"
cd "$base"
sha256sum -c "$recipe/training_inputs.sha256"
work="$out/isolated"
mkdir -p "$work"
# Copies are generated from verified sources. The main checkout stays intact.
cp -a "$base/src" "$base/scripts" "$work/"
analysis_source="$base/src/obc_lt/analysis/prior_sensitivity.py"
if [[ ! -f "$analysis_source" ]]; then
    analysis_source="$out/deploy_prior_sensitivity.py"
fi
expected_analysis=$(cat "$recipe/prior_sensitivity.sha256")
printf '%s  %s\n' "$expected_analysis" "$analysis_source" | sha256sum -c -
mkdir -p "$work/src/obc_lt/analysis"
cp "$analysis_source" "$work/src/obc_lt/analysis/prior_sensitivity.py"
ln -sfn "$base/data" "$work/data"
cd "$work"
patch --batch --forward --no-backup-if-mismatch -p0 < "$recipe/train_prior.patch"
export PYTHONPATH="$work/src"
exec "$python" -u "$recipe/run.py" "$@"
