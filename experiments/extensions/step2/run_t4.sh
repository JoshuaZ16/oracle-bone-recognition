#!/usr/bin/env bash
set -euo pipefail

base=/opt/obc-lt
python=/opt/obc-venv/bin/python
recipe=$(cd "$(dirname "$0")" && pwd)
scratch=/dev/shm/obc-lt-step2
mkdir -p "$scratch/runs"
exec 9>"$recipe/queue.lock"
flock -n 9
cd "$base"
sha256sum -c "$recipe/frozen_inputs.sha256"

# Copy the source tree to a new location and apply the single experimental patch.
# Use the manifest and image files from the original project and keep new output in tmpfs.
mkdir -p "$scratch/project"
cd "$scratch/project"
cp -a "$base/src" "$base/scripts" .
ln -sfn "$base/data" data
patch --batch --forward --no-backup-if-mismatch -p0 < "$recipe/train_prior.patch"
export PYTHONPATH="$scratch/project/src"
export TORCH_HOME="$base/data/cache/torch"
export CUBLAS_WORKSPACE_CONFIG=:4096:8

for strength in 05 10; do
    run="$scratch/runs/extension_s2_train_prior${strength}_s42_t0"
    if [[ -f "$run/TRAIN_COMPLETE.json" ]]; then
        continue
    fi
    resume=()
    if [[ -f "$run/config.yaml" && -f "$run/env.json" ]]; then
        resume=(--resume)
    fi
    date -Is
    "$python" -u scripts/train.py --config "$recipe/train_prior_${strength}.yaml" \
        --split-seed 42 --train-seed 0 --run-dir "$run" "${resume[@]}"
done
date -Is
printf 'TRAIN_QUEUE_COMPLETE\n'
