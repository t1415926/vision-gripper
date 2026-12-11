"""Record non-Git deployment delta against preserved archive; no commits claimed."""
import difflib,hashlib,json,tarfile
from pathlib import Path
root=Path.cwd();out=root/'outputs/native-expert-change-20261029';before={}
with tarfile.open(out/'before.tar.gz') as archive:
    for member in archive.getmembers():
        if member.isfile():before[member.name]=archive.extractfile(member).read()
changes=[];patch=[]
for folder in ('vision_arm','scripts','tests','configs','docs'):
    for path in sorted((root/folder).rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts:continue
        name=str(path.relative_to(root));new=path.read_bytes();old=before.get(name)
        if old==new:continue
        changes.append(dict(path=name,status='added' if old is None else 'modified',before_sha256=hashlib.sha256(old).hexdigest() if old is not None else None,after_sha256=hashlib.sha256(new).hexdigest()))
        try:patch.extend(difflib.unified_diff((old or b'').decode().splitlines(True),new.decode().splitlines(True),fromfile='before/'+name,tofile='after/'+name))
        except UnicodeDecodeError:pass
with (out/'change-manifest.json').open('x') as f:json.dump(dict(git_metadata=False,baseline_archive_sha256=hashlib.sha256((out/'before.tar.gz').read_bytes()).hexdigest(),changes=changes),f,indent=2)
with (out/'changes.patch').open('x') as f:f.writelines(patch)
print(len(changes),'changed/added files; no Git commit')
