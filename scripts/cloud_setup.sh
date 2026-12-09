#!/usr/bin/env bash
set -euo pipefail
# Run from the extracted project root, using an existing GPU/CUDA-capable Python.
python -m pip install -r requirements-gpu.txt
python -m pip install -e .
python -I scripts/prepare_data.py
# Reuse the packaged ImageNet weights; no extra download is needed.
export TORCH_HOME="$PWD/data/cache/torch"
python -I scripts/preflight.py --require-cuda --output experiments/preflight_gpu.json
# A pilot consumes GPU time; run this command only after choosing the rental host.
python -I scripts/train.py --config experiments/configs/resnet18_pilot.yaml --split-seed 42 --train-seed 0
