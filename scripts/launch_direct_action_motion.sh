#!/usr/bin/env bash
# Explicitly invoked formal GPU launcher; never waits for or preempts occupied GPUs.
set -euo pipefail
cd /aidata/Dts/vison-arm
export PYTHONPATH="$PWD/.local/smolvla-deps/lerobot-9f45b7b37cc4b33f8ecdb503aa4d209370bd528d/src:$PWD"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=0,2 NPROC=2 TRAIN_PYTHON=/home/Dts/.conda/envs/Dts/bin/python
if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <audited-preparation-directory> <new-output-directory>" >&2; exit 2
fi
PREP="$1"
OUTPUT="$2"
"$TRAIN_PYTHON" - "$PREP" "$OUTPUT" <<'PY'
import json,subprocess,sys
from pathlib import Path
from vision_arm.training.wrist_data import digest
prep,out=map(Path,sys.argv[1:])
if out.exists(): raise SystemExit("Output exists; refusing overwrite")
audit=json.loads((prep/"audit.json").read_text())
if audit["errors"] or audit["train_val_group_overlap"]: raise SystemExit("Dataset audit failed")
if digest(prep/"manifest.json")!=audit["manifest_sha256"]: raise SystemExit("Manifest changed")
# GPU and BF16 smoke evidence must be produced separately after CPU checks pass.
smoke=json.loads((prep/"gpu-smoke-passed.json").read_text())
if smoke.get("status")!="passed" or smoke.get("gpus")!=[0,2] or smoke.get("manifest_sha256")!=audit["manifest_sha256"]: raise SystemExit("GPU smoke required")
from scripts.smoke_direct_action_motion_gpu import check_gpus
check_gpus()
PY
exec scripts/launch_wrist_training.sh --manifest "$PREP/manifest.json" --output "$OUTPUT" \
  --policy-type direct_action_motion --chunk-size 5 --n-action-steps 5 \
  --steps 50000 --batch-size 8 --grad-accum 2 --workers 2 \
  --lr 1e-4 --backbone-lr 1e-5 --precision bf16 --device cuda \
  --warmup-steps 1000 --log-every 10 --eval-every 500 --save-every 1000 \
  --val-max-samples 8192 --action-eval-samples 64 --seed 42
