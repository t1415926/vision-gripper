"""Reuse byte-identical upstream LIBERO assets from the PRO checkout."""
import hashlib
import json
import shutil
from pathlib import Path

root = Path(__file__).resolve().parents[1]
tree = json.loads((root / 'setup/libero-assets-manifest.json').read_text())
prefix = 'libero/libero/assets/'
source = root / 'third_party/LIBERO-PRO/liberopro/liberopro/assets'
target = root / 'third_party/LIBERO/libero/libero/assets'
count = 0
for item in tree['tree']:
    if item['type'] != 'blob' or not item['path'].startswith(prefix):
        continue
    relative = item['path'][len(prefix):]
    src = source / relative
    content = src.read_bytes()
    digest = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
    if digest != item['sha']:
        raise ValueError(f'Upstream asset hash mismatch: {relative}')
    dst = target / relative
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.read_bytes() != content:
        shutil.copy2(src, dst)
    count += 1
assert count == 585, count
print(f'Verified and prepared {count} upstream LIBERO asset files.')
