#!/usr/bin/env bash
# Run on ai-lab; tmux keeps training alive when SSH disconnects.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$ROOT/.local/tmux-package/bin:$PATH"
SESSION=sam-dense-4gpu
MODE="${1:-setup}"
if [[ $# -gt 0 ]]; then shift; fi
case "$MODE" in setup|check|smoke|train|resume|attach|status) ;; *) echo 'Usage: manage_sam_dense_tmux.sh {setup|check|smoke|train|resume|attach|status} [--output DIR]' >&2; exit 2;; esac
command -v tmux >/dev/null
if ! tmux has-session -t "=$SESSION" 2>/dev/null; then
  tmux new-session -d -s "$SESSION" -n control -c "$ROOT"
  tmux set-option -w -t "$SESSION:control" remain-on-exit on
  tmux new-window -d -t "$SESSION:" -n gpu -c "$ROOT" 'watch -n 5 nvidia-smi'
fi
case "$MODE" in
  setup) echo "Ready: bash scripts/manage_sam_dense_tmux.sh attach (no training started)"; exit 0;;
  attach) exec tmux attach-session -t "=$SESSION";;
  status) exec tmux list-panes -s -t "=$SESSION" -F '#{session_name}:#{window_name} dead=#{pane_dead} exit=#{pane_dead_status} command=#{pane_current_command}';;
esac
WINDOW=train
if [[ "$MODE" == check ]]; then WINDOW=preflight; fi
TARGET="$SESSION:$WINDOW"
if tmux list-windows -t "=$SESSION" -F '#{window_name}' | grep -qx "$WINDOW"; then
  if [[ "$(tmux display-message -p -t "$TARGET" '#{pane_dead}')" != 1 ]]; then
    echo "$TARGET is still running; attach to inspect it." >&2; exit 2
  fi
else
  tmux new-window -d -t "$SESSION:" -n "$WINDOW" -c "$ROOT"
  tmux set-option -w -t "$TARGET" remain-on-exit on
fi
mkdir -p "$ROOT/reports/sam-dense-mask-fusion"
LOG="$ROOT/reports/sam-dense-mask-fusion/tmux-$MODE-$(date +%Y%m%d-%H%M%S)-$$.log"
printf -v RUN '%q ' /home/Dts/.conda/envs/Dts/bin/python -u "$ROOT/scripts/launch_sam_dense_4gpu.py" "$MODE" "$@"
printf -v LOG_QUOTED '%q' "$LOG"
printf -v COMMAND 'bash -o pipefail -c %q' "$RUN 2>&1 | tee $LOG_QUOTED"
tmux respawn-pane -k -t "$TARGET" -c "$ROOT" "$COMMAND"
echo "Started $MODE in $TARGET; log: $LOG"
echo "Attach: bash scripts/manage_sam_dense_tmux.sh attach; detach: Ctrl-b then d"
