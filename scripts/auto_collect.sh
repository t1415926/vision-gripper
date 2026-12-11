#!/usr/bin/env bash
set -euo pipefail
cd /aidata/Dts/vison-arm
export PATH=/home/Dts/.conda/envs/Dts/bin:$PATH
export CONDA_PREFIX=/home/Dts/.conda/envs/Dts
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="/aidata/Dts/vison-arm/.local/tmux-runtime/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
TMUX_BIN=/aidata/Dts/vison-arm/.local/tmux-runtime/usr/bin/tmux
CAMPAIGN=${2:-/aidata/Dts/vison-arm/outputs/campaign-train-4gpu-visible-v2-20261029}
SESSION=vision-collect-4gpu
WORKERS=${3:-4}
GPUS=${4:-0,1,2,3}
case "${1:-status}" in
  start)
    test -f "$CAMPAIGN/campaign.json"
    [[ "$WORKERS" =~ ^[0-9]+$ ]] && (( WORKERS >= 1 && WORKERS <= 64 )) || { echo "workers must be 1..64"; exit 2; }
    [[ "$GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "gpus must be comma-separated nonnegative integers"; exit 2; }
    ./scripts/sim-python scripts/collect_campaign.py check --output "$CAMPAIGN"
    if "$TMUX_BIN" has-session -t "$SESSION" 2>/dev/null; then echo "Already running: $SESSION"; exit 0; fi
    test ! -e "$CAMPAIGN/STOP" || { echo "STOP is set; remove it explicitly before resuming"; exit 1; }
    printf -v RUN_COMMAND '%q run %q %q %q' /aidata/Dts/vison-arm/scripts/auto_collect.sh "$CAMPAIGN" "$WORKERS" "$GPUS"
    "$TMUX_BIN" new-session -d -s "$SESSION" "$RUN_COMMAND"
    echo "Started tmux session: $SESSION" ;;
  run)
    # Record nonzero campaign exits in addition to per-attempt/per-scene logs.
    set +e
    ./scripts/sim-python scripts/collect_campaign.py run --output "$CAMPAIGN" --timeout 300 --reserve-gib 100 --workers "$WORKERS" --gpus "$GPUS" 2>&1 | tee -a "$CAMPAIGN/runner.log"
    code=${PIPESTATUS[0]}
    printf '%s exit_code=%s\n' "$(date -Is)" "$code" >> "$CAMPAIGN/launcher-exits.log"
    exit "$code" ;;
  status) ./scripts/sim-python scripts/collect_campaign.py status --output "$CAMPAIGN" ;;
  attach) exec "$TMUX_BIN" attach-session -t "$SESSION" ;;
  pause) touch "$CAMPAIGN/STOP"; echo "Will stop after the current attempt finishes" ;;
  *) echo 'Usage: scripts/auto_collect.sh {start|status|attach|pause} [campaign-directory] [workers=4] [gpu-ids=0,1,2,3]' >&2; exit 2 ;;
esac
