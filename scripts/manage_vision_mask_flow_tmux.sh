#!/usr/bin/env bash
# Run an explicitly bounded command in its own tmux window; never kill a live pane.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$ROOT/.local/tmux-package/bin:$PATH"
SESSION=vision-mask-flow
MODE="${1:-status}"
if [[ $# -gt 0 ]]; then shift; fi
case "$MODE" in
  status) exec tmux list-panes -s -t "=$SESSION" -F '#{session_name}:#{window_name} dead=#{pane_dead} exit=#{pane_dead_status}';;
  attach) exec tmux attach-session -t "=$SESSION";;
  run) ;;
  *) echo 'Usage: manage_vision_mask_flow_tmux.sh {status|attach|run COMMAND...}' >&2; exit 2;;
esac
[[ $# -gt 0 ]] || { echo 'An explicit bounded test/training command is required' >&2; exit 2; }
if ! tmux has-session -t "=$SESSION" 2>/dev/null; then
  tmux new-session -d -s "$SESSION" -n control -c "$ROOT"
fi
mkdir -p "$ROOT/reports/vision-mask-flow"
NAME="run-$(date +%Y%m%d-%H%M%S)-$$"
LOG="$ROOT/reports/vision-mask-flow/$NAME.log"
printf -v COMMAND '%q ' "$@"
printf -v LOG_QUOTED '%q' "$LOG"
printf -v WRAPPED 'bash -o pipefail -c %q' "$COMMAND 2>&1 | tee $LOG_QUOTED"
tmux new-window -d -t "$SESSION:" -n "$NAME" -c "$ROOT"
tmux set-option -w -t "$SESSION:$NAME" remain-on-exit on
tmux send-keys -t "$SESSION:$NAME" "exec $WRAPPED" Enter
echo "Started $SESSION:$NAME; log=$LOG"
