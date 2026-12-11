"""One-time, explicit output archival; run on ai-lab with --apply after review."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path('/aidata/Dts/vison-arm')
OUT = ROOT / 'outputs'

def signature(path):
    entries = [path] + (sorted(path.rglob('*')) if path.is_dir() else [])
    rows = []
    total = 0
    for p in entries:
        s = p.lstat()
        rows.append((str(p.relative_to(path)), s.st_dev, s.st_ino, s.st_mode, s.st_size if not p.is_dir() else 0, s.st_mtime_ns, os.readlink(p) if p.is_symlink() else ''))
        if p.is_file() and not p.is_symlink():
            total += s.st_size
    return dict(entries=len(rows), bytes=total, signature=hashlib.sha256(json.dumps(rows).encode()).hexdigest())

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--apply', action='store_true'); a = ap.parse_args()
    assert ROOT.is_dir() and OUT.is_dir()
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d-%H%M%S')
    archive = ROOT / 'outputs-archive' / stamp
    candidates = {}
    for p in OUT.iterdir():
        n = p.name
        if n.startswith('fake-policy-libero-'): candidates[p] = ('mock-policy', 'Fake policy integration test')
        elif 'backup' in n: candidates[p] = ('development-backups', 'Development source/config backup')
    for name in ['schema-stage2-20261029', 'mask-stage3-20261029', 'grasp-stage4-20261029', 'collector-stage5-20261029', 'inspection-stage6-20261029', 'batch-preflight-20261029', 'campaign-preflight-v1-20261029', 'batch-dev20-20261029', 'deployment-20261029', 'setup', 'native-expert-change-20261029']:
        p = OUT / name
        if p.exists(): candidates[p] = ('functional-tests', 'Development/preflight/function-test artifacts; preserved in archive')
    for p in (OUT / 'training-runs').glob('dts-real-smoke*'):
        run = json.loads((p / 'run.json').read_text())
        assert run['args']['stop_after'] <= 3, p
        candidates[p] = ('training-smoke', 'Training/load/resume smoke test, stop_after <= 3')
    for name in ['campaign-train-v1-20261029', 'campaign-train-parallel-v2-20261029']:
        p = OUT / name
        if p.exists():
            status = json.loads((p / 'status.json').read_text())
            assert status['counts'] == {'pending': status['planned']} and not list(p.rglob('*.h5'))
            candidates[p] = ('superseded-plans', 'Unstarted collection plan; all tasks pending, no HDF5 data')
    p = OUT / 'campaign-train-4gpu-v3-20261029-deleted.json'
    if p.exists(): candidates[p] = ('historical-records', 'Historical deletion record; preserved, not executed')
    refs = []
    for folder in ['configs', 'scripts', 'vision_arm']:
        for p in (ROOT / folder).rglob('*'):
            if p.is_file() and p.suffix in {'.py', '.json', '.yaml', '.yml', '.toml', '.sh'} and p.name != Path(__file__).name:
                refs.append((str(p.relative_to(ROOT)), p.read_text(errors='replace')))
    for folder in ['training-prepared', 'training-runs/wrist-smolvla-v1', 'validation', 'mask-experiments', 'inference-preview', 'latency']:
        for p in (OUT / folder).rglob('*.json'):
            if p.stat().st_size < 30_000_000:
                refs.append((str(p.relative_to(ROOT)), p.read_text(errors='replace')))
    live = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit(): continue
        try:
            if proc.stat().st_uid != os.getuid(): continue
            cmd = (proc / 'cmdline').read_bytes().replace(b'\x00', b' ').decode(errors='replace')
            if int(proc.name) == os.getpid(): continue
            live.append((proc.name + ':cmd', cmd))
            for f in [proc / 'cwd', *list((proc / 'fd').iterdir())]:
                try:
                    if 'tensorboard_data_server' in cmd and f.parent.name == 'fd':
                        flags = next(line.split()[1] for line in (proc / 'fdinfo' / f.name).read_text().splitlines() if line.startswith('flags:'))
                        if int(flags, 8) & os.O_ACCMODE == os.O_RDONLY: continue
                    live.append((proc.name + ':' + f.name, os.readlink(f)))
                except OSError: pass
        except (OSError, PermissionError): pass
    moves = []; skipped = []
    for p, (category, reason) in sorted(candidates.items()):
        relative = str(p.relative_to(ROOT))
        matches = [name for name, text in refs if relative in text or str(p) in text]
        active = [name for name, text in live if str(p) in text or relative in text]
        if matches or active:
            skipped.append(dict(source=str(p), references=matches, active=active)); continue
        moves.append(dict(source=str(p), destination=str(archive / category / p.relative_to(OUT)), category=category, reason=reason, before=signature(p), status='planned'))
    report = dict(date=stamp, root=str(ROOT), archive=str(archive), moves=moves, skipped=skipped, delete=False, original_internal_paths='Historical files remain unchanged; use source/destination mapping or restore before replaying archived runs.')
    print(json.dumps(dict(archive=str(archive), moves=[{k:v for k,v in x.items() if k!='before'} | {'bytes':x['before']['bytes']} for x in moves], skipped=skipped, bytes=sum(x['before']['bytes'] for x in moves)), indent=2), flush=True)
    if not a.apply: return
    archive.mkdir(parents=True, exist_ok=False)
    manifest = archive / 'migration.json'
    def save():
        tmp = manifest.with_suffix('.tmp'); tmp.write_text(json.dumps(report, indent=2)); tmp.replace(manifest)
    save()
    for x in moves:
        src = Path(x['source']); dst = Path(x['destination'])
        assert signature(src) == x['before'], f'Changed since inspection: {src}'
        dst.parent.mkdir(parents=True, exist_ok=True)
        assert not dst.exists()
        assert src.stat().st_dev == dst.parent.stat().st_dev, 'Require same-filesystem rename'
        src.rename(dst)
        x['after'] = signature(dst)
        assert x['after'] == x['before'] and not src.exists(), f'Verification failed: {dst}'
        x['status'] = 'verified'; save()
    report['complete'] = True
    report['remaining_top_level'] = sorted(p.name for p in OUT.iterdir())
    save()
    (archive / 'README.md').write_text('# Test output archive\n\nNo files deleted. Same-filesystem rename with before/after recursive inode, size and mtime verification.\n\nSee migration.json for exact old/new paths and dependency skips. Internal historical absolute paths were not rewritten. To restore a selected item, ensure its original path is absent, then rename the destination back to the source listed in the manifest. Do not overwrite newer outputs.\n')
    print('VERIFIED ' + str(manifest), flush=True)

if __name__ == '__main__': main()
