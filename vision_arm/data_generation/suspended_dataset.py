"""Deterministic collection plans, independent audits and training manifests."""
from collections import Counter
from dataclasses import replace
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
EXPERT='suspended-geometry-fsm-v1'

def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    from .batch import save as atomic
    atomic(path,value)

def sources():
    paths=[p for folder in ('vision_arm/data_generation','vision_arm/datasets')
           for p in (ROOT/folder).rglob('*.py')]
    paths += [ROOT/'scripts/collect_suspended_dataset.py',ROOT/'scripts/collect_dynamic_dataset_parallel.py',
              ROOT/'scripts/collect_dynamic_dataset.py',ROOT/'vision_arm/training/wrist_data.py',ROOT/'vision_arm/sim.py']
    paths += list((ROOT/'configs/data_generation').glob('suspended*.json'))
    paths += [ROOT/'configs/data_generation/suspended_target_grasp.yaml']
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}

def verify(root):
    root=Path(root)
    if sha(root/'plan.json')!=(root/'plan.sha256').read_text().strip():raise ValueError('Plan hash changed')
    plan=read(root/'plan.json')
    for name,digest in plan['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Runtime source changed: '+name)
    for name,digest in plan['texture_sha256'].items():
        if sha(name)!=digest:raise ValueError('Texture changed: '+name)
    return plan

def make_plan(spec,output):
    from .config import load_config
    from .suspended_assets import TARGETS,texture_paths
    from .suspended_visibility import VisibilityPolicy
    if isinstance(spec,(str,Path)):spec=read(spec)
    expected={'version','targets','positions','backgrounds','motions','repeats','seed','visibility'}
    if set(spec)!=expected or spec['version']!=1:raise ValueError('Unknown collection spec fields/version')
    for key in ('targets','positions','backgrounds','motions'):
        if not isinstance(spec[key],list) or not spec[key]:raise ValueError('Nonempty '+key+' required')
        ids=[x['id'] if isinstance(x,dict) else x for x in spec[key]]
        if len(set(ids))!=len(ids):raise ValueError('Duplicate '+key+' IDs')
    if type(spec['repeats']) is not int or not 1<=spec['repeats']<=100:raise ValueError('repeats must be 1..100')
    if type(spec['seed']) is not int or not 0<=spec['seed']<2**32:raise ValueError('Invalid seed')
    policy=VisibilityPolicy(**spec['visibility'])
    base=load_config(ROOT/'configs/data_generation/suspended_target_grasp.yaml')
    rows=[];texture_hashes={}
    for asset,pos,bg,motion in itertools.product(spec['targets'],spec['positions'],spec['backgrounds'],spec['motions']):
        if set(pos)!= {'id','xyz'}:raise ValueError('Position requires id/xyz')
        if set(motion)!= {'id','config'}:raise ValueError('Motion requires id/config')
        group=':'.join((asset,pos['id'],bg,motion['id']))
        group_hash=hashlib.sha256(group.encode()).hexdigest()
        # Entire condition groups stay together, including all retry/repeat seeds.
        split=('test' if int(group_hash[:8],16)%10==0 else 'val' if int(group_hash[:8],16)%10==1 else 'train')
        for path in texture_paths(bg).values():texture_hashes[str(path)]=sha(path)
        for repeat in range(spec['repeats']):
            seed=int(hashlib.sha256(f"{spec['seed']}:{group}:{repeat}".encode()).hexdigest()[:8],16)
            rng=np.random.default_rng(seed)
            xyz=(np.asarray(pos['xyz'],float)+rng.uniform(-.002,.002,3)).tolist()
            raw=dict(enabled=True,**TARGETS[asset],background_style=bg,start_at_approach=True,
                     origin_position=xyz,seed=seed,**motion['config'])
            raw['start_delay_s']=float(rng.uniform(.75,1.25))
            c=replace(base,seed=seed,suspension=raw,image_size=256)
            rows.append(dict(id=f'{len(rows):06d}',group=group,split=split,repeat=repeat,
                target_variant=asset,position_id=pos['id'],background=bg,motion_id=motion['id'],config=c.to_dict()))
    out=Path(output).resolve()
    if Path('/aidata/Dts') not in out.parents:raise ValueError('Output must be below /aidata/Dts')
    out.mkdir(parents=True,exist_ok=False)
    payload=dict(version=1,expert=EXPERT,spec=spec,visibility=policy.to_dict(),
        requested_successes=len(rows),attempts=rows,source_sha256=sources(),
        texture_sha256=texture_hashes,split_counts=dict(Counter(x['split'] for x in rows)),
        qualification='Candidates only until actual path visibility, expert grasp and archive audit pass',
        timing_mode='synchronous; simulation pauses during inference')
    save(out/'plan.json',payload);(out/'plan.sha256').write_text(sha(out/'plan.json')+'\n')
    return dict(output=str(out),candidates=len(rows),split_counts=payload['split_counts'])

def audit_episode(folder,policy):
    """Recompute visibility and compare every stored frame/action to independent logs."""
    import h5py
    from .suspended_visibility import VisibilityPolicy,measure
    from vision_arm.datasets.reader import validate_file
    folder=Path(folder);result=read(folder/'result.json')
    if not result.get('path'):return dict(passed=False,reason='no_published_episode')
    validation=validate_file(result['path'])
    records=[json.loads(line) for line in (folder/'diagnostics.jsonl').open()]
    obs=[r for r in records if r['event']=='observation']
    actions=[r for r in records if r['event']=='action_intent']
    n=validation['transitions'];errors=[];failures=[];checks=0
    if [r['event'] for r in records]!=['observation']+['action_intent','observation']*n:
        raise ValueError('Nonconsecutive observation/action journal')
    policy=VisibilityPolicy(**policy);first_grasp=None
    with h5py.File(result['path'],'r') as f:
        target=validation['metadata']['target_identity']
        for i,row in enumerate(obs):
            if row['step']!=i or row['target']!=target:raise ValueError('Identity/frame step mismatch')
            for name,digest in row['frame_sha256'].items():
                if hashlib.sha256(np.ascontiguousarray(f[name][i]).tobytes()).hexdigest()!=digest:
                    raise ValueError('Frame digest mismatch')
            truth=row['diagnostic_truth'][target]
            if first_grasp is None and truth['grasped']:first_grasp=i
            required=policy.scope=='entire_episode' or first_grasp is None
            m=measure(f['observations/wrist_mask'][i],bool(f['observations/wrist_mask_valid'][i]),policy)
            if required and not m['passed']:failures.append(dict(step=i,**m))
            if row['independent_wrist_mask_equal'] is not None:
                checks+=1
                if not row['independent_wrist_mask_equal']:errors.append('independent_geom_mask_mismatch')
            state=row['motion_state']
            np.testing.assert_allclose(state['target_position'],truth['position'],atol=1e-12,rtol=0)
        for i,row in enumerate(actions):
            np.testing.assert_array_equal(np.array(row['action'],np.float32),f['actions/control'][i])
        meta=validation['metadata'];cfg=meta['config']['suspension']
        # Reconstruct contiguous unassisted hold and displacement from raw archived
        # contact evidence and actual applied wrench; no InteractionController label.
        anchor=None;duration=0.;last_time=None;qualified=False;distance=0.
        for row in obs:
            e=row['evaluation'];evidence=e['physical_contact'];state=row['motion_state']
            wrench=np.array(e['actual_external_wrench'])
            force_ok=np.linalg.norm(state['tracking_force'])<=cfg['assistance_force_tolerance_n']
            force_ok &= np.linalg.norm(state['applied_torque'])<=cfg['assistance_torque_tolerance_nm']
            if cfg['gravity_assistance']:
                force_ok &= np.linalg.norm(wrench[:3]-state['gravity_force'])<=cfg['assistance_force_tolerance_n']
            else:
                force_ok &= np.linalg.norm(wrench[:3])<=cfg['assistance_force_tolerance_n']
                force_ok &= np.linalg.norm(state['gravity_force'])<=cfg['assistance_force_tolerance_n']
            force_ok &= np.linalg.norm(wrench[3:])<=cfg['assistance_torque_tolerance_nm']
            qualified=(row['diagnostic_truth'][target]['grasped'] and evidence['bilateral'] and evidence['closed']
                and evidence['relative_speed_mps']<cfg['relative_speed_mps']
                and evidence['relative_drift_m']<cfg['relative_position_m']
                and evidence['relative_angle_rad']<cfg['relative_angle_rad']
                and force_ok and not state['failure_reason'] and not evidence['unsafe_collision'])
            dt=0. if last_time is None else row['sim_time']-last_time;last_time=row['sim_time']
            pos=np.array(row['diagnostic_truth'][target]['position'])
            if qualified:
                if anchor is None:anchor=pos.copy()
                duration+=dt
            else:anchor=None;duration=0.
            distance=0. if anchor is None else float(np.linalg.norm(pos-anchor))
        physical=bool(qualified and duration>=cfg['evaluation_hold_s'] and distance>=cfg['transport_distance_m'])
        if not physical:errors.append('independent_physical_acceptance_failed')
        if failures:errors.append('visibility_rejected')
        if not checks:errors.append('missing_independent_geom_audit')
        if not result['custom_success'] or not meta['custom_success']:errors.append('collection_not_successful')
    return dict(passed=not errors,errors=errors,visibility_failures=failures,observations=n+1,
        exact_frame_action_pairs=True,independent_geom_checks=checks,
        independently_measured_hold_s=duration,independently_measured_transport_m=distance,
        acceptance_mode='gravity_assisted_teaching' if cfg['gravity_assistance'] else 'fully_unassisted',
        episode_sha256=sha(result['path']))

def qualify(config,policy,folder):
    """Run actual free target path under physical forces with a stationary open robot."""
    from .config import GraspConfig
    from .scene import GraspScene
    from .suspended_visibility import VisibilityPolicy,VisibilityAudit
    from .experts.base import read_truth
    from .batch import save
    cfg=GraspConfig(**config);folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    audit=VisibilityAudit(VisibilityPolicy(**policy));failure=None;steps=0
    with GraspScene(cfg) as scene:
        obs=scene.reset();driver=scene.sim.motion_driver
        duration=max(5.,driver.path_info['preview_duration_s'])
        if duration>120.:raise ValueError('Full reference path exceeds 120s qualification budget; not qualified')
        if duration*cfg.control_hz>=cfg.max_steps:raise ValueError('Qualification horizon too short for full path')
        with (folder/'path.jsonl').open('x') as log:
            while True:
                truth=read_truth(scene);row=audit.update(obs,truth.grasped)
                state=driver.get_state();log.write(json.dumps(dict(visibility=row,state=state))+'\n')
                if not row['passed']:failure='path_visibility_rejected';break
                if state['failure_reason']:failure=state['failure_reason'];break
                if obs.sim_time>=duration:break
                result=scene.step([0,0,0,0,0,0,-1]);obs=result.observation;steps+=1
                if result.done:failure='path_terminated';break
        report=dict(passed=failure is None,reason=failure,steps=steps,duration_s=obs.sim_time,
                    visibility=audit.report(),path=driver.path_info)
        save(folder/'qualification.json',report)
    return report

def publish(root,plan):
    """Single writer; only successful independently audited episodes enter manifest."""
    root=Path(root);states=[]
    for row in plan['attempts']:
        path=root/'states'/(row['id']+'.json')
        if path.exists():states.append(read(path))
    good=[s for s in states if s['status']=='success']
    status=dict(planned=len(plan['attempts']),completed=len(states),successful=len(good),
        pending=len(plan['attempts'])-len(states),success_shortfall=len(plan['attempts'])-len(good),
        counts=dict(Counter(s['status'] for s in states)),
        coverage={key:dict(Counter(s[key] for s in good)) for key in
                  ('target_variant','position_id','background','motion_id','split')})
    save(root/'status.json',status);save(root/'successful-trajectories.json',good)
    if good:
        import h5py
        from vision_arm.training.wrist_data import Moments,state_array,CAMERA,STATE_FIELDS
        from vision_arm.datasets.schema import CONTROLLER
        moments={k:Moments() for k in ('observation.state','action')};episodes=[]
        for s in good:
            p=Path(s['result']['path']);st=p.stat()
            with h5py.File(p,'r') as f:
                meta=json.loads(f.attrs['metadata_json']);n=len(f['actions/control'])
                episodes.append(dict(path=str(p),episode_id=meta['episode_id'],scene=s['group'],
                    initial_state=meta['config']['initial_state'],split=s['split'],
                    instruction=meta['instruction'],transitions=n,size=st.st_size,mtime_ns=st.st_mtime_ns,
                    invisible_frames=int((f['observations/wrist_mask'][:].sum(axis=(1,2))==0).sum())))
                if s['split']=='train':
                    moments['observation.state'].add(state_array(f,slice(0,n)))
                    moments['action'].add(f['actions/control'][:])
        if all(m.n for m in moments.values()):
            save(root/'training-manifest.json',dict(version=1,camera=CAMERA,state_fields=list(STATE_FIELDS),
                state_dim=9,action_dim=7,image_hw=[256,256],controller=CONTROLLER,
                image_transform='vertical_flip_only',control_hz=20,episodes=episodes,
                normalization={k:v.result() for k,v in moments.items()},
                source_index=str(root/'successful-trajectories.json'),source_sha256=sha(root/'successful-trajectories.json'),
                summary={split:dict(episodes=sum(e['split']==split for e in episodes),
                    frames=sum(e['transitions'] for e in episodes if e['split']==split),
                    invisible_frames=sum(e['invisible_frames'] for e in episodes if e['split']==split))
                         for split in ('train','val','test')},
                split_provenance='Immutable whole target/position/texture/motion groups; repeats never cross splits',
                timing_mode=plan['timing_mode'],suspension_collection=True))
    return status
