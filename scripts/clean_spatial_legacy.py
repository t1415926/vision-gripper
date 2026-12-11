"""Select and independently re-audit 300 legacy trajectories without deleting sources."""
import json,random
from pathlib import Path
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from vision_arm.data_generation.suspended_dataset import read,save,audit_episode,publish,sha
root=Path('/aidata/Dts/vison-arm/outputs/suspended-full-20261116-133037')
out=Path('/aidata/Dts/vison-arm/outputs/spatial-v2-legacy-300-20261117')
out.mkdir(exist_ok=False);(out/'states').mkdir();(out/'audits').mkdir()
groups=defaultdict(list)
for s in read(root/'successful-trajectories.json'):
    groups[(s['target_variant'],s['background'],s['motion_id'])].append(s)
rng=random.Random(20261117)
candidates=[]
for key in sorted(groups):
    pool=groups[key];rng.shuffle(pool);positions=Counter()
    for _ in range(2):
        row=min(pool,key=lambda x:positions[x['position_id']])
        pool.remove(row);positions[row['position_id']]+=1;candidates.append(row)
assert len(candidates)==300
policy=read(root/'plan.json')['visibility']
def check(s):
    audit=audit_episode(s['directory'],policy)
    if not audit['passed']:raise RuntimeError('Legacy audit failed '+s['id'])
    if sha(s['result']['path'])!=s['audit']['episode_sha256']:raise RuntimeError('Source changed')
    save(out/'audits'/(s['id']+'.json'),audit);save(out/'states'/(s['id']+'.json'),s)
    return s['id']
with ThreadPoolExecutor(max_workers=2) as pool:
    for i,f in enumerate(as_completed([pool.submit(check,s) for s in candidates]),1):
        print(i,f.result(),flush=True)
plan=dict(attempts=candidates,timing_mode='synchronous; simulation pauses during inference')
save(out/'plan.json',dict(**plan,source=str(root),method='two per target/background/motion combination; position diversity tie break',seed=20261117))
save(out/'cleaning-report.json',dict(selected=300,source_successes=10937,excluded_from_new_dataset=10637,
    originals_preserved=True,independently_reaudited=300,coverage={k:dict(Counter(s[k] for s in candidates)) for k in ('target_variant','background','motion_id','position_id','split')}))
print(json.dumps(publish(out,plan),indent=2),flush=True)
