#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
LEROBOT_SOURCE="${LEROBOT_SOURCE:-$ROOT/.local/smolvla-deps/lerobot-9f45b7b37cc4b33f8ecdb503aa4d209370bd528d/src}"
if [[ -d "$LEROBOT_SOURCE/lerobot" ]]; then
  export PYTHONPATH="$LEROBOT_SOURCE:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
else
  export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
fi
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
# Select GPUs explicitly with CUDA_VISIBLE_DEVICES. NPROC must match that selection.
# Default to the requested ai-lab Dts environment; allow explicit overrides.
exec "${TRAIN_PYTHON:-/home/Dts/.conda/envs/Dts/bin/python}" -m torch.distributed.run \
  --standalone --nproc_per_node="${NPROC:-1}" \
  scripts/train_wrist_smolvla.py "$@"
