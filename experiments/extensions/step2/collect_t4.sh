#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."
host=obc-train-t4
scratch=/dev/shm/obc-lt-step2/runs
remote_recipe=/opt/obc-lt/experiments/extensions/step2
output=experiments/results/long_tail_step2
ssh_flags=(-o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8)
transport='ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8'
mkdir -p "$output"
rsync -a -e "$transport" "$host:$remote_recipe/queue.log" "$output/t4_queue.log"

for strength in 05 10; do
    run="extension_s2_train_prior${strength}_s42_t0"
    target="experiments/runs/$run"
    if ssh -T "${ssh_flags[@]}" "$host" "test -f '$scratch/$run/TRAIN_COMPLETE.json'"; then
        if [[ -d "$target" ]]; then
            rsync -a --exclude='*.tmp' -e "$transport" "$host:$scratch/$run/" "$target/"
        else
            rsync -a --exclude='*.tmp' -e "$transport" "$host:$scratch/$run/" "$target.partial/"
            mv "$target.partial" "$target"
        fi
    elif [[ ${1:-} == --checkpoint ]] &&
            ssh -T "${ssh_flags[@]}" "$host" "test -f '$scratch/$run/last.pt'"; then
        # last.pt is atomic and contains the full epoch history. It is authoritative on resume.
        rsync -a --exclude='*.tmp' --exclude=outputs -e "$transport" \
            "$host:$scratch/$run/" "$target.partial/"
    fi
done
