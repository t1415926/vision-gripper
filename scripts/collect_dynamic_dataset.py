"""Immutable paired dynamic recollection, resumable successes, explicit failed quotas.

Uses software EGL by default to avoid taking GPUs from running experiments.
Original scene/state split labels are inherited, never recomputed from survivors.
"""
import argparse
from collections import Counter,defaultdict
import fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
EXPERT='dynamic-geometry-fsm-v1'

def read(p):return json.loads(Path(p).read_text())
def save(p,data):
 from vision_arm.data_generation.batch import save as atomic
 atomic(p,data)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def assignments(episodes):
 """Balance speed within scene/split, retaining every source row exactly once."""
 groups=defaultdict(list)
 for i,e in enumerate(episodes):groups[(e['scene'],e['split'])].append((i,e))
 assigned={};totals=Counter()
 for group,items in sorted(groups.items()):
  items.sort(key=lambda pair:hashlib.sha256(pair[1]['episode_id'].encode()).digest())
  for i,e in items:
   speed=min((1,3,5),key=lambda n:(totals[n],n))
   assigned[i]=speed;totals[speed]+=1
 return assigned

def plan(source,output):
 from vision_arm.data_generation.config import GraspConfig
 m=read(source);idx=read(m['source_index']);by_path={str(Path(x['result']['path']).resolve()):x for x in idx}
 out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
 speeds=assignments(m['episodes']);attempts=[];groups={}
 for i,e in enumerate(m['episodes']):
  key=(e['scene'],e['initial_state']);previous=groups.setdefault(key,e['split'])
  if previous!=e['split']:raise ValueError('Source split leaks scene/state')
  row=by_path[str(Path(e['path']).resolve())];c=dict(row['config'])
  from vision_arm.data_generation.layouts import get_layout,split_for
  if split_for(get_layout(c['task_name']),c['initial_state'])=='test':raise ValueError('Frozen test state in source manifest')
  c.update(max_steps=600,motion=dict(enabled=True,type='global_loop',loop_radius_m=.15,speed_mps=speeds[i]/100,
      start_delay_s=1.,acceleration_mps2=.05,direction_xy=[1.,0.],seed=42))
  GraspConfig(**c)
  attempts.append(dict(id=f'{i:06d}',source_episode_id=e['episode_id'],source_path=e['path'],split=e['split'],speed_cm_s=speeds[i],config=c))
 sources={str(p.relative_to(ROOT)):sha(p) for folder in ['vision_arm','scripts','configs'] for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in ('.py','.json','.yaml','.bddl')}
 payload=dict(version=1,expert=EXPERT,source_manifest=str(Path(source).resolve()),source_manifest_sha256=sha(source),
  requested_successes=len(attempts),planned_source_cases=len(attempts),speed_counts=dict(Counter(speeds.values())),
  split_counts=dict(Counter(e['split'] for e in m['episodes'])),source_sha256=sources,attempts=attempts,
  policy='One paired attempt per original successful episode. Failed or unsafe cases retained; never counted as successful or replaced with static data. Success shortfall explicitly reported.')
 save(out/'plan.json',payload);(out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
 save(out/'source-manifest.json',m)
 return dict(root=str(out),planned=len(attempts),speeds=payload['speed_counts'],splits=payload['split_counts'])

def check(root):
 root=Path(root);p=root/'plan.json'
 if sha(p)!=(root/'plan.sha256').read_text().strip():raise ValueError('Plan hash mismatch')
 m=read(p)
 for name,h in m['source_sha256'].items():
  if sha(ROOT/name)!=h:raise ValueError('Code changed since planning: '+name)
 return m

def indices(root,m):
 states=[];success=[]
 for row in m['attempts']:
  p=root/'states'/(row['id']+'.json')
  if p.exists():
   s=read(p);states.append(s)
   if s['status']=='success':success.append(s)
 counts=Counter(s['status'] for s in states)
 status=dict(planned=len(m['attempts']),requested_successes=m['requested_successes'],counts=dict(counts),
  pending=len(m['attempts'])-len(states),successful=len(success),success_shortfall=m['requested_successes']-len(success),
  speed_success_counts=dict(Counter(x['speed_cm_s'] for x in success)),updated_at=time.time())
 save(root/'status.json',status);save(root/'all-attempts.json',states);save(root/'successful-trajectories.json',success)
 return status

def worker(root,identifier):
 from vision_arm.data_generation.config import GraspConfig
 from vision_arm.data_generation.collector import collect_episode
 from scripts.validate_collected_episode import audit
 root=Path(root);m=read(root/'plan.json');row=next(x for x in m['attempts'] if x['id']==identifier)
 out=root/'attempts'/identifier
 result=collect_episode(GraspConfig(**row['config']),out,expert_name=EXPERT)
 if result.get('path'):
  report=audit(out);save(out/'dynamic-audit.json',report)
  if result['custom_success'] and (not report['dynamic_audit'] or not report['dynamic_audit']['tracking_actions']):raise ValueError('No dynamic demonstration evidence')
 return result

def training_manifest(root,m):
 """Train statistics from train only; preserve original split even after rejections."""
 import h5py
 from vision_arm.training.wrist_data import Moments,state_array
 source=read(root/'source-manifest.json');records=read(root/'successful-trajectories.json');episodes=[]
 moments={k:Moments() for k in ['observation.state','action']}
 for r in records:
  p=Path(r['result']['path']);st=p.stat()
  with h5py.File(p,'r') as f:
   meta=json.loads(f.attrs['metadata_json']);n=len(f['actions/control']);cfg=meta['config']
   episodes.append(dict(path=str(p),episode_id=meta['episode_id'],scene=cfg['task_name'],initial_state=cfg['initial_state'],
       split=r['split'],instruction=cfg['instruction'],transitions=n,size=st.st_size,mtime_ns=st.st_mtime_ns,
       invisible_frames=int((f['observations/wrist_mask_status'][:n]==1).sum()),speed_cm_s=r['speed_cm_s']))
   if r['split']=='train':moments['observation.state'].add(state_array(f,slice(0,n)));moments['action'].add(f['actions/control'][:])
 if not episodes or not all(x.n for x in moments.values()):return
 result={k:v for k,v in source.items() if k not in ('episodes','normalization','summary','source_index','source_sha256')}
 result.update(source_index=str(root/'successful-trajectories.json'),source_sha256=sha(root/'successful-trajectories.json'),episodes=episodes,
  normalization={k:v.result() for k,v in moments.items()},summary={split:dict(episodes=sum(e['split']==split for e in episodes),frames=sum(e['transitions'] for e in episodes if e['split']==split),invisible_frames=sum(e['invisible_frames'] for e in episodes if e['split']==split)) for split in ['train','val']},
  split_provenance='Inherited original manifest scene/state groups; never recomputed',dynamic_collection=True)
 save(root/'training-manifest.json',result)

def run(root,limit=None):
 root=Path(root).resolve()
 with (root/'scheduler.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);m=check(root);count=0
  (root/'logs').mkdir(exist_ok=True)
  for row in m['attempts']:
   if (root/'STOP').exists() or (limit is not None and count>=limit):break
   state=root/'states'/(row['id']+'.json')
   if state.exists():continue
   if shutil.disk_usage(root).free<500*1024**3:
    save(root/'resource-wait.json',dict(reason='disk below 500 GiB reserve',time=time.time()));break
   out=root/'attempts'/row['id'];save(root/'active.json',dict(id=row['id'],split=row['split'],speed_cm_s=row['speed_cm_s'],scene=row['config']['task_name'],target=row['config']['target'],pid=os.getpid()))
   if out.exists():
    result=read(out/'result.json') if (out/'result.json').exists() else {}
    valid=(out/'dynamic-audit.json').exists()
    status='success' if valid and result.get('custom_success') else 'interrupted'
    error='Existing attempt preserved; not silently retried'
   else:
    with (root/'logs'/(row['id']+'.log')).open('x') as log:
     try:code=subprocess.run([sys.executable,str(ROOT/'scripts/collect_dynamic_dataset.py'),'worker','--output',str(root),'--id',row['id']],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=1800).returncode
     except subprocess.TimeoutExpired:code=124
    result=read(out/'result.json') if (out/'result.json').exists() else {}
    valid=(out/'dynamic-audit.json').exists()
    status='success' if code==0 and valid and result.get('custom_success') else 'failure' if code==0 else 'error'
    error=read(out/'error.json').get('detail') if (out/'error.json').exists() else (None if code==0 else 'worker_exit_'+str(code))
   save(state,{**row,'status':status,'directory':str(out),'result':result,'error':error})
   count+=1;s=indices(root,m);print(row['id'],status,s,flush=True)
   if count==1 or count%50==0:training_manifest(root,m)
  status=indices(root,m);training_manifest(root,m);save(root/'last-run.json',status)
  if status['pending']==0:save(root/'finished.json',dict(**status,completion='quota_met' if status['success_shortfall']==0 else 'completed_with_shortfall'))
  return status

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['plan','run','worker','status']);p.add_argument('--output',required=True);p.add_argument('--source');p.add_argument('--id');p.add_argument('--limit',type=int);a=p.parse_args()
 if a.command=='plan':r=plan(a.source,a.output)
 elif a.command=='worker':r=worker(a.output,a.id)
 elif a.command=='run':r=run(a.output,a.limit)
 else:r=indices(Path(a.output),read(Path(a.output)/'plan.json'))
 print(json.dumps(r,ensure_ascii=False))
