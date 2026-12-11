#!/usr/bin/env bash
# Install only into the pre-existing, dedicated ai-lab environment.
set -euo pipefail
SIM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SIM_ROOT"
unset PYTHONPATH
export PYTHONNOUSERSITE=1
SIM_PY=(/home/anaconda3/bin/conda run --no-capture-output -p /home/Dts/.conda/envs/Dts python)
"${SIM_PY[@]}" -c 'import sys; assert sys.prefix == "/home/Dts/.conda/envs/Dts", sys.prefix; assert sys.version_info[:2] == (3,11)'
mkdir -p third_party .local
for SIM_REPO in LIBERO LIBERO-PRO; do
  SIM_REV="$("${SIM_PY[@]}" -c 'import json,sys; print(json.load(open("setup/sources.json"))[sys.argv[1]]["commit"])' "$SIM_REPO")"
  if [[ -d "third_party/$SIM_REPO" ]]; then
    [[ "$(cat "third_party/$SIM_REPO/.source-commit")" == "$SIM_REV" ]] || { echo "Unverified existing source: $SIM_REPO" >&2; exit 1; }
  else
    curl -L --fail --retry 3 -o ".local/$SIM_REPO.tar.gz" "https://codeload.github.com/RLinf/$SIM_REPO/tar.gz/$SIM_REV"
    SIM_STAGE="$(mktemp -d "third_party/.${SIM_REPO}.XXXXXX")"
    tar -xzf ".local/$SIM_REPO.tar.gz" -C "$SIM_STAGE" --strip-components=1
    printf '%s\n' "$SIM_REV" > "$SIM_STAGE/.source-commit"
    mv "$SIM_STAGE" "third_party/$SIM_REPO"
  fi
done
"${SIM_PY[@]}" -m pip install 'torch==2.6.0+cu126' --index-url https://download.pytorch.org/whl/cu126
"${SIM_PY[@]}" -m pip install -c setup/sim-constraints.txt -e third_party/LIBERO -e third_party/LIBERO-PRO 'imageio[ffmpeg]' pytest -r setup/remote-requirements.txt
./scripts/sim-python scripts/prepare_libero_assets.py
./scripts/sim-python -m pip check
