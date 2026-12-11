#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${TRAIN_PYTHON:-/home/Dts/.conda/envs/Dts/bin/python}"
REV=9f45b7b37cc4b33f8ecdb503aa4d209370bd528d
DEPS="$ROOT/.local/smolvla-deps"
mkdir -p "$DEPS" "$ROOT/reports/dts-training-env"
"$PYTHON" -m pip freeze > "$ROOT/reports/dts-training-env/before-$(date +%Y%m%d-%H%M%S).txt"
"$PYTHON" -m pip install -r "$ROOT/setup/smolvla-dts-requirements.txt"
"$PYTHON" -m pip install --no-deps 'torchvision==0.21.0+cu126' --index-url https://download.pytorch.org/whl/cu126
# Source import deliberately avoids installing unrelated upstream extras and their
# Python>=3.12 / torch>=2.7 requirements. Only our SmolVLA path is validated here.
if [[ ! -d "$DEPS/lerobot-$REV/src/lerobot" ]]; then
  ARCHIVE="$(mktemp)"
  trap 'rm -f "$ARCHIVE"' EXIT
  curl --fail --location "https://codeload.github.com/huggingface/lerobot/tar.gz/$REV" -o "$ARCHIVE"
  tar -xzf "$ARCHIVE" -C "$DEPS"
fi
"$PYTHON" "$ROOT/scripts/patch_lerobot_py311.py" "$DEPS/lerobot-$REV/src"
PYTHONPATH="$DEPS/lerobot-$REV/src:$ROOT" "$PYTHON" -c \
  'from vision_arm.smolvla.modeling_mask_smolvla import MaskSmolVLAPolicy; import torch, torchvision; print(torch.__version__, torchvision.__version__)'
"$PYTHON" -m pip check
