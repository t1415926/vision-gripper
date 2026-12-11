"""Quota-based independently initialized multi-object spatial expert collection."""
import argparse,json,os,sys,time,hashlib,subprocess,shutil,fcntl
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import numpy as np
from scipy.spatial.transform import Rotation
from vision_arm.data_generation.suspended_dataset import ROOT,read,save,sha
from vision_arm.data_generation.spatial_config import FAMILIES
from vision_arm.data_generation.config import load_config,GraspConfig
from vision_arm.data_generation.suspended_assets import TARGETS,BACKGROUNDS
from scripts.collect_suspended_dataset import worker_env
POLICY=dict(minimum_pixels=32,edge_margin_pixels=2,scope='entire_episode')
EXPERT='spatial-multi-expert-v2'
MOTIONS=('hover','linear_1','linear_3','linear_5','ellipse_1','ellipse_3')
# Separate immutable robot pose bank; no function of sampled target coordinates.
ROBOT_BANK={
 'tilted':[((.39,-.03,.59),(0,-35,0)),((.42,.04,.61),(0,-25,0)),((.40,-.06,.61),(0,-45,-8))],
 'side':[((.39,-.02,.51),(0,-80,0)),((.40,.02,.53),(0,-80,0)),((.39,-.03,.53),(0,-80,-5))],
 'geometry':[((.47,-.03,.65),(0,-10,0)),((.39,.02,.59),(0,-40,0)),((.42,-.05,.62),(0,-25,0))],
 'intercept':[((.40,-.03,.60),(0,-40,0)),((.42,.04,.62),(0,-30,0)),((.38,-.06,.59),(0,-50,0))],
}

def seed_for(family,index,stream):
    return int(hashlib.sha256(f'spatial-v2:{family}:{index}:{stream}'.encode()).hexdigest()[:8],16)

def candidate(family,index):
    rs=seed_for(family,index,'robot');ts=seed_for(family,index,'objects')
    rr=np.random.default_rng(rs);tr=np.random.default_rng(ts)
    bank=int(rr.integers(0,len(ROBOT_BANK[family])))
    home,angles=ROBOT_BANK[family][bank]
    home=(np.asarray(home)+rr.uniform(-.012,.012,3)).tolist()
    angles=(np.asarray(angles)+rr.uniform(-3,3,3)).tolist()
    target=list(TARGETS)[index%5];other=list(TARGETS)[int(tr.integers(0,5))]
    motion=MOTIONS[(index//5)%6] if family!='intercept' else MOTIONS[1+(index//5)%5]
    bg=list(BACKGROUNDS)[1:][(index//30)%5]
    # Independent target stream, not derived from robot reset position/orientation.
    xyz=tr.uniform([.48,-.055,.40],[.58,.055,.52])
    if family=='side':xyz=tr.uniform([.43,-.035,.49],[.51,.035,.59])
    otherxyz=tr.uniform([.46,.105,.39],[.59,.15,.53])
    objangles=tr.uniform([-15,-15,-65],[15,15,65])
    if family=='geometry':objangles=tr.uniform([-30,-30,-90],[30,30,90])
    if family=='side':objangles=tr.uniform([-5,-5,-15],[5,5,15])
    quat=Rotation.from_euler('xyz',objangles,degrees=True).as_quat()[[3,0,1,2]].tolist()
    angle=float(tr.uniform(25,60)) if family=='tilted' else float(tr.uniform(75,85)) if family=='side' else float(tr.uniform(15,65))
    azimuth=float(tr.choice([-25,0,25])) # Radial approach in camera-facing half-space.
    if family=='geometry':angle=0.
    config=load_config(ROOT/'configs/data_generation/suspended_target_grasp.yaml').to_dict()
    config.update(seed=ts,settle_steps=0,max_steps=320,
       instruction='Grasp the masked object and carry it while maintaining a stable grasp.')
    mode='hover' if motion=='hover' else 'linear_pingpong_3d' if motion.startswith('linear') else 'ellipse_3d'
    speed=0. if motion=='hover' else int(motion.rsplit('_',1)[-1])*.01
    direction=np.asarray([float(tr.uniform(-.4,.4)),float(tr.choice([-1,1])),float(tr.uniform(-.5,.5))])
    suspension=dict(config['suspension'])
    suspension.update(**TARGETS[target],background_style=bg,start_at_approach=False,
        origin_position=xyz.tolist(),origin_orientation=quat,motion_type=mode,speed_mps=speed,
        direction_xyz=direction.tolist(),plane_normal=[1.,0.,.3],half_range_m=.04,
        ellipse_radii_m=[.035,.025],start_delay_s=0.,seed=ts,
        workspace_lower=[.30,-.23,.22],workspace_upper=[.70,.23,.72])
    config['suspension']=suspension
    config['spatial']=dict(family=family,robot_position=home,robot_euler_deg=angles,robot_seed=rs,
        object_seed=ts,approach_angle_deg=angle,approach_azimuth_deg=azimuth,closing_axis=1,
        distractor_variant=other,distractor_position=otherxyz.tolist(),
        distractor_motion='hover' if index%2==0 else 'linear_pingpong_3d')
    group=f'{family}:{target}:{other}:{bank}:{motion}:{bg}'
    h=int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%10
    split='test' if h==0 else 'val' if h==1 else 'train'
    return dict(id=f'{family}-{index:06d}',family=family,index=index,group=group,split=split,
       target_variant=target,distractor_variant=other,position_id=f'independent-{bank}',
       background=bg,motion_id=motion,config=GraspConfig(**config).to_dict())

def pin_sources():
    paths=list((ROOT/'vision_arm/data_generation').rglob('*.py'))+list((ROOT/'vision_arm/datasets').rglob('*.py'))
    paths+=[ROOT/'scripts/collect_spatial_v2.py',ROOT/'vision_arm/sim.py']
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}

def verify(root):
    c=read(root/'campaign.json')
    for n,d in c['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Runtime source changed: '+n)
    return c

def motion_audit(folder,row):
    # Actual target displacement BEFORE first robot contact, never post-grasp transport.
    records=[]
    for line in (folder/'diagnostics.jsonl').open():
        d=json.loads(line)
        if d['event']=='observation':records.append(d)
    first=next((i for i,d in enumerate(records) if d['evaluation']['physical_contact']['robot_contact']),len(records)-1)
    pre=records[:first+1]
    xyz=np.asarray([d['diagnostic_truth']['cube_1']['position'] for d in pre])
    disp=float(np.linalg.norm(xyz-xyz[0],axis=1).max())
    maximum_speed=max(float(np.linalg.norm(d['motion_state']['target_velocity'])) for d in pre)
    from scipy.spatial.transform import Rotation
    import h5py
    closing=next((d for d in records if d['evaluation']['physical_contact']['bilateral']),None)
    actual_angle=None
    if closing is not None:
        with h5py.File(read(folder/'result.json')['path']) as f:
            q=f['observations/eef_quat'][closing['step']]
            actual_angle=float(np.rad2deg(np.arccos(np.clip(-Rotation.from_quat(q).as_matrix()[2,2],-1,1))))
    family_ok=actual_angle is not None
    if row['family']=='tilted':family_ok &= actual_angle is not None and 20<=actual_angle<=70
    if row['family']=='side':family_ok &= actual_angle is not None and 70<=actual_angle<=100
    wrong=any(d['evaluation'].get('wrong_targets') for d in records)
    moving=row['motion_id']!='hover'
    # No observation waiting is introduced to pass this acceptance gate.
    passed=family_ok and not wrong and (not moving or (disp>=.005 and maximum_speed>=.005))
    result=dict(passed=bool(passed),actual_grasp_tilt_deg=actual_angle,family_pose_passed=bool(family_ok),wrong_target_seen=bool(wrong),actual_precontact_displacement_m=disp,actual_precontact_peak_speed_mps=maximum_speed,
                precontact_s=pre[-1]['sim_time'],dynamic=moving,
                initial_objects=records[0]['diagnostic_truth'],
                initialization=read(folder/'motion-path.json')['spatial_initialization'])
    save(folder/'spatial-audit.json',result);return result

def worker(args):
    from vision_arm.data_generation.collector import collect_episode
    from vision_arm.data_generation.suspended_dataset import audit_episode
    root=Path(args.output);verify(root);row=read(root/'candidates'/(args.id+'.json'))
    folder=root/'attempts'/row['id']
    result=collect_episode(GraspConfig(**row['config']),folder,expert_name=EXPERT,visibility_policy=POLICY)
    audit=audit_episode(folder,POLICY) if result.get('custom_success') else dict(passed=False,reason=result.get('termination_reason'))
    save(folder/'suspended-audit.json',audit)
    ma=motion_audit(folder,row) if result.get('transitions',0)>0 else dict(passed=False)
    save(folder/'receipt.json',dict(passed=bool(audit['passed'] and ma['passed']),
          result=result,audit=audit,spatial_audit=ma))
    print('RECEIPT',row['id'],bool(audit['passed'] and ma['passed']),flush=True)

def execute(root,row,slot):
    folder=root/'attempts'/row['id'];start=time.time();error=None
    fresh=not folder.exists()
    try:
        if fresh:
            with (root/'logs'/(row['id']+'.log')).open('x') as log:
                subprocess.run([sys.executable,str(Path(__file__).resolve()),'worker','--output',str(root),'--id',row['id']],
                    cwd=ROOT,env=worker_env(slot[0],2),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
        receipt=read(folder/'receipt.json')
        if not fresh and receipt.get('result',{}).get('custom_success'):
            from vision_arm.data_generation.suspended_dataset import audit_episode
            audit=audit_episode(folder,POLICY);spatial=motion_audit(folder,row)
            receipt=dict(result=receipt['result'],audit=audit,spatial_audit=spatial,
                         passed=bool(audit['passed'] and spatial['passed']))
        if receipt['passed']:
            p=Path(receipt['result']['path'])
            if folder.resolve() not in p.resolve().parents or sha(p)!=receipt['audit']['episode_sha256']:
                raise ValueError('Receipt hash/path mismatch')
        state=dict(**row,**receipt,status='success' if receipt['passed'] else 'failure')
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'
        state=dict(**row,status='error',passed=False)
    state.update(gpu=slot[0],lane=slot[1],started_at=start,finished_at=time.time(),error=error,directory=str(folder))
    return state

def summary(root,states=None):
    if states is None:states=[read(p) for p in (root/'states').glob('*.json')]
    good=[s for s in states if s['status']=='success']
    return dict(attempted=len(states),successful=len(good),counts=dict(Counter(s['status'] for s in states)),
       per_family=dict(Counter(s['family'] for s in good)),
       dynamic_by_family={f:dict(Counter('static' if s['motion_id']=='hover' else 'dynamic' for s in good if s['family']==f)) for f in FAMILIES},
       updated_at=time.time())

def publish(root,campaign):
    from vision_arm.data_generation.suspended_dataset import publish as publish_manifest
    states=[read(p) for p in sorted((root/'states').glob('*.json'))]
    # Existing publisher retains the student interface and computes train-only normalization.
    report=publish_manifest(root,dict(attempts=states,timing_mode='synchronous; simulation pauses during inference'))
    save(root/'quota-status.json',summary(root));return report

def run(args):
    if not 1<=args.workers_per_gpu<=4 or len(set(args.gpus))!=len(args.gpus):raise ValueError('Invalid worker slots')
    root=Path(args.output).resolve()
    with (root/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        campaign=verify(root)
        states=[read(p) for p in (root/'states').glob('*.json')]
        counts=Counter(s['family'] for s in states if s['status']=='success')
        motion_counts=Counter((s['family'],s['motion_id']) for s in states if s['status']=='success')
        indices={f:1+max((s['index'] for s in states if s['family']==f),default=-1) for f in FAMILIES}
        active={};reserved=Counter();reserved_motion=Counter();started=time.time();turn=0
        slots=[(g,l) for g in args.gpus for l in range(args.workers_per_gpu)]
        from scripts.collect_dynamic_dataset_parallel import gpu_memory
        with ThreadPoolExecutor(max_workers=len(slots)) as pool:
            while True:
                stop=(root/'STOP').exists() or shutil.disk_usage(root).free<args.disk_reserve_gib*1024**3
                if not stop:
                    for slot in slots:
                        if slot in [v[1] for v in active.values()]:continue
                        families=[f for f in FAMILIES if counts[f]+reserved[f]<campaign['quota_per_family'] and indices[f]<campaign['max_candidates_per_family']]
                        if args.limit and len(states)+len(active)>=args.limit:break
                        if not families:break
                        if gpu_memory().get(slot[0],0)<8192:continue
                        f=next(FAMILIES[(turn+k)%len(FAMILIES)] for k in range(len(FAMILIES)) if FAMILIES[(turn+k)%len(FAMILIES)] in families)
                        turn=(FAMILIES.index(f)+1)%len(FAMILIES)
                        # Enforce per-motion quotas, so success filtering cannot erase dynamic conditions.
                        row=None
                        while indices[f]<campaign['max_candidates_per_family']:
                            row=candidate(f,indices[f]);indices[f]+=1
                            quota=campaign['motion_quotas'][f][row['motion_id']]
                            if motion_counts[(f,row['motion_id'])]+reserved_motion[(f,row['motion_id'])]<quota:break
                            row=None
                        if row is None:continue
                        save(root/'candidates'/(row['id']+'.json'),row)
                        future=pool.submit(execute,root,row,slot)
                        active[future]=(row,slot);reserved[f]+=1;reserved_motion[(f,row['motion_id'])]+=1
                save(root/'active.json',dict(pid=os.getpid(),started_at=started,workers=[dict(id=r['id'],gpu=s[0],lane=s[1]) for r,s in active.values()],updated_at=time.time()))
                save(root/'quota-status.json',summary(root,states))
                if not active:
                    reason='STOP' if (root/'STOP').exists() else 'disk_reserve' if stop else 'quota_complete' if all(counts[f]>=campaign['quota_per_family'] for f in FAMILIES) else 'limit' if args.limit and len(states)>=args.limit else 'candidate_budget_exhausted'
                    save(root/'completion.json',dict(reason=reason,successes=dict(counts),finished_at=time.time()));break
                done,_=wait(active,timeout=10,return_when=FIRST_COMPLETED)
                for future in done:
                    row,slot=active.pop(future);state=future.result();f=row['family'];reserved[f]-=1;reserved_motion[(f,row['motion_id'])]-=1
                    states.append(state);save(root/'states'/(row['id']+'.json'),state)
                    if state['status']=='success':counts[f]+=1;motion_counts[(f,row['motion_id'])]+=1
                    print(row['id'],state['status'],dict(counts),flush=True)
        return publish(root,campaign)

def init(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=False)
    for name in ('states','candidates','attempts','logs'):(root/name).mkdir()
    q=args.quota
    if q%6:raise ValueError('Quota must be divisible by 6')
    quotas={f:{m:(q//6 if f!='intercept' else 0 if m=='hover' else q//5) for m in MOTIONS} for f in FAMILIES}
    if q%5:raise ValueError('Quota must be divisible by 5')
    config=dict(version=2,expert=EXPERT,quota_per_family=q,max_candidates_per_family=q*8,
                source_sha256=pin_sources(),motion_quotas=quotas,visibility=POLICY,
                robot_initialization='Independent robot pose bank and RNG stream; collision/visibility rejection only',
                scene_objects=2,created_at=time.time())
    save(root/'campaign.json',config);print(json.dumps(config,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('init');a.add_argument('--output',required=True);a.add_argument('--quota',type=int,default=3000)
    a=sub.add_parser('worker');a.add_argument('--output',required=True);a.add_argument('--id',required=True)
    a=sub.add_parser('run');a.add_argument('--output',required=True);a.add_argument('--gpus',nargs='+',type=int,default=[0,1,2,3]);a.add_argument('--workers-per-gpu',type=int,default=2);a.add_argument('--limit',type=int);a.add_argument('--disk-reserve-gib',type=int,default=200)
    a=sub.add_parser('status');a.add_argument('--output',required=True)
    args=p.parse_args()
    if args.command=='init':init(args)
    elif args.command=='worker':worker(args)
    elif args.command=='run':print(json.dumps(run(args),indent=2))
    else:print(json.dumps(summary(Path(args.output)),indent=2))
if __name__=='__main__':main()
