#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p experiments/overnight
if ! mkdir experiments/overnight/local_sync.lock 2>/dev/null; then exit 0; fi
trap 'rmdir experiments/overnight/local_sync.lock' EXIT
remote_root=obc-train-t4:/opt/obc-lt/experiments/
while true; do
  date '+%Y-%m-%dT%H:%M:%S%z'
  # Mutable checkpoints are copied after a run seals them, rather than on every epoch.
  if rsync -a --exclude '*.tmp' --exclude '.*' --exclude 'local_sync*' --exclude best.pt --exclude last.pt --exclude baseline.joblib --exclude outputs/ "$remote_root" experiments/; then
    sealed=$(ssh -o BatchMode=yes -o ConnectTimeout=15 obc-train-t4 'find /opt/obc-lt/experiments/runs -mindepth 2 -maxdepth 2 -type f \( -name TRAIN_COMPLETE.json -o -name EVAL_COMPLETE.json -o -name selection.json \) -printf "%h\n" | sort -u')
    while IFS= read -r directory; do
      test -n "$directory" || continue
      runname=${directory##*/}
      if [[ ! "$runname" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then printf 'SKIP_INVALID_RUN_NAME\n'; continue; fi
      if ! rsync -a --exclude '*.tmp' --exclude '.*' "obc-train-t4:$directory/" "experiments/runs/$runname/"; then
        printf 'RUN_COPY_RETRY_NEXT_PASS %s\n' "$runname"
      fi
    done <<< "$sealed"
    state=$(ssh -o BatchMode=yes -o ConnectTimeout=15 obc-train-t4 'test -f /opt/obc-lt/experiments/overnight/status.json && cat /opt/obc-lt/experiments/overnight/status.json || true')
    printf '%s\n' "$state" > experiments/overnight/local_sync_remote_state.json
    if printf '%s' "$state" | /usr/bin/python3 -c 'import json,sys; x=json.load(sys.stdin);sys.exit(0 if x.get("task")=="compute_finished" else 1)' 2>/dev/null; then
      # A run can finish after the sealed-list snapshot. One complete final pass closes that race.
      if rsync -a --exclude '*.tmp' --exclude '.*' --exclude 'local_sync*' "$remote_root" experiments/; then
        printf 'REMOTE_COMPUTE_FINISHED_LOCAL_COPY_DONE; agent review and all-file hash verification required\n'
        break
      fi
    fi
  fi
  sleep 120
done
