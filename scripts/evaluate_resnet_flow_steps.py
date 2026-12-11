"""Paired held-out closed-loop evaluation; frozen manifest, resumable results."""
import argparse, collections, hashlib, json, os, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def save(p,x):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,ensure_ascii=False));t.replace(p)
def summarize(root):
    manifest=json.loads((root/'manifest.json').read_text()); rows=[]
    for p in sorted((root/'runs').glob('*/result.json')):
        r=json.loads(p.read_text());c=json.loads((p.parent/'config.json').read_text())
        rows.append(dict(case=p.parent.name.split('-steps')[0],steps=c['model']['num_steps'],scene=c['scene']['task_name'],target=c['scene']['target'],result=r,folder=str(p.parent)))
    output={}
    for n in [10,5,2,1]:
        group=[r for r in rows if r['steps']==n];counts=collections.Counter(r['result']['reason'] for r in group)
        completed=[r for r in group if r['result']['reason'] not in ('error','cancelled')]
        output[n]=dict(planned=len(manifest['cases']),finished=len(group),completed=len(completed),counts=dict(counts),success_rate_completed=sum(r['result']['reason']=='success' for r in completed)/len(completed) if completed else None)
        times=[]
        for r in group:
            events=[json.loads(l) for l in (Path(r['folder'])/'events.jsonl').read_text().splitlines()]
            times += [e['timing']['end_to_end']*1000 for e in events if e['event']=='query'][1:]
        output[n]['latency_ms']=dict(n=len(times),p50=float(np.percentile(times,50)),p95=float(np.percentile(times,95))) if times else None
    paired={}
    baseline={r['case']:r for r in rows if r['steps']==10 and r['result']['reason'] not in ('error','cancelled')}
    for n in [5,2,1]:
        pairs=[(baseline[r['case']],r) for r in rows if r['steps']==n and r['case'] in baseline and r['result']['reason'] not in ('error','cancelled')]
        paired[n]=dict(completed_pairs=len(pairs),both_success=sum(a['result']['reason']=='success' and b['result']['reason']=='success' for a,b in pairs),only_10_success=sum(a['result']['reason']=='success' and b['result']['reason']!='success' for a,b in pairs),only_candidate_success=sum(a['result']['reason']!='success' and b['result']['reason']=='success' for a,b in pairs),both_failed=sum(a['result']['reason']!='success' and b['result']['reason']!='success' for a,b in pairs))
    save(root/'paired-comparisons.json',paired)
    breakdown=[]
    for n in [10,5,2,1]:
        for dimension in ['scene','target']:
            for value in sorted({r[dimension] for r in rows}):
                group=[r for r in rows if r['steps']==n and r[dimension]==value]
                completed=[r for r in group if r['result']['reason'] not in ('error','cancelled')]
                successes=sum(r['result']['reason']=='success' for r in completed)
                breakdown.append(dict(steps=n,dimension=dimension,value=value,finished=len(group),completed=len(completed),successes=successes,rate=successes/len(completed) if completed else None))
    save(root/'breakdown.json',breakdown)
    import csv
    with (root/'summary.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['steps','planned','finished','completed','success','rate','error','cancelled','p50_ms','p95_ms'])
        for n,r in output.items():
            lat=r['latency_ms'] or {};w.writerow([n,r['planned'],r['finished'],r['completed'],r['counts'].get('success',0),r['success_rate_completed'],r['counts'].get('error',0),r['counts'].get('cancelled',0),lat.get('p50'),lat.get('p95')])
    save(root/'summary.json',output);return output

def prepare(root):
    import h5py
    run=ROOT/'outputs/training-runs/vision-resnet50-imagenet-4gpu-20261105-150649'
    m=json.loads((run/'manifest.json').read_text());source=json.loads(Path(m['source_index']).read_text())
    ids={e['episode_id']:e for e in m['episodes'] if e['split']=='val'}
    by_scene=collections.defaultdict(list)
    for r in source:
        eid=r['result']['episode_id']
        if eid not in ids:continue
        e=ids[eid]
        with h5py.File(e['path']) as f:c=json.loads(f.attrs['metadata_json'])['config']
        by_scene[c['task_name']].append(dict(id=eid,scene=c,source=e['path']))
    priority=[];rest=[]
    for scene,group in sorted(by_scene.items()):
        group.sort(key=lambda c:hashlib.sha256(('flow-steps-20261106:'+c['id']).encode()).hexdigest())
        chosen=[group[0]]
        chosen.append(next((c for c in group[1:] if c['scene']['target']!=group[0]['scene']['target']),group[1]))
        priority+=chosen;rest += [c for c in group if c not in chosen]
    cases=priority+rest
    assert len(cases)==1371 and len({c['id'] for c in cases})==1371
    root.mkdir(parents=True,exist_ok=False);(root/'runs').mkdir()
    save(root/'manifest.json',dict(checkpoint=json.loads((run/'latest.json').read_text())['checkpoint'],source_manifest=str(run/'manifest.json'),source_sha256=hashlib.sha256((run/'manifest.json').read_bytes()).hexdigest(),num_steps=[10,5,2,1],pilot_cases=len(priority),cases=cases,noise_seed=100000,execute_steps=5,empty_mask_policy='continue',max_steps=400,workers=3))
    print(json.dumps(dict(root=str(root),cases=len(cases),pilot=len(priority),rollouts=len(cases)*4)),flush=True)

def worker(root,index):
    import torch,h5py
    from vision_arm.validation import runner
    from vision_arm.validation.adapters import VisionMaskFlowAdapter
    torch.set_num_threads(2)
    manifest=json.loads((root/'manifest.json').read_text()); held=None
    class Reused(VisionMaskFlowAdapter):
        def load(self,c):
            if not hasattr(self,'policy'): super().load(c)
            else:self.cfg.num_steps=self.policy.config.num_steps=self.policy.model.config.num_steps=c['num_steps']
        def close(self): self.reset()
    held=Reused()
    original=runner.GraspBackend
    current={}
    class CheckedBackend(original):
        def reset(self,folder):
            identity=super().reset(folder);o,_=self.observe()
            with h5py.File(current['source']) as f:
                rgb=f['observations/wrist_rgb'][0];mask=f['observations/wrist_mask'][0]
                state=np.concatenate([f['observations/joint_pos'][0],f['observations/gripper_qpos'][0]])
            checks=dict(rgb_equal=bool(np.array_equal(o.rgb,rgb)),mask_equal=bool(np.array_equal(o.mask,mask)),state_max_abs=float(np.max(np.abs(o.state-state))))
            save(Path(folder)/'initial-observation-check.json',checks)
            if not checks['rgb_equal'] or not checks['mask_equal'] or checks['state_max_abs']>1e-5: raise ValueError('Initial observation differs from held-out demonstration: '+str(checks))
            return identity
    runner.GraspBackend=CheckedBackend
    for case_index,case in enumerate(manifest['cases']):
        if case_index%3!=index:continue
        # Rotate ordering across cases; all settings use identical task and noise seed.
        order=manifest['num_steps'];offset=case_index%4;order=order[offset:]+order[:offset]
        for n in order:
            folder=root/'runs'/('%04d-steps%d'%(case_index,n))
            if (folder/'result.json').exists():continue
            if (root/'STOP').exists():return
            if folder.exists():raise RuntimeError('Incomplete run requires review: '+str(folder))
            c=dict(backend='grasp',scene=case['scene'],model=dict(adapter='vision_mask_flow',checkpoint=manifest['checkpoint'],num_steps=n,chunk_size=50,device='cuda:0'),execute_steps=5,max_steps=400,control_hz=20,empty_mask_policy='continue',noise_seed=100000,warmup_queries=1,inputs=['wrist_rgb','target_mask','joint_pos','gripper_qpos'])
            current.clear();current.update(case)
            start=time.time();r=runner.run(c,folder,adapter_factory=lambda:held)
            with (root/('worker-%d.jsonl'%index)).open('a') as f:f.write(json.dumps(dict(case=case_index,steps=n,reason=r['reason'],seconds=time.time()-start))+chr(10))
            print(json.dumps(dict(case=case_index,steps=n,reason=r['reason'],seconds=time.time()-start)),flush=True)
            if r['reason'] in ('error','cancelled'):
                (root/'STOP').touch();raise RuntimeError('Evaluation stopped for review: '+str(folder))
    save(root/('worker-%d-complete.json'%index),dict(complete=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','worker','summary']);p.add_argument('--root',required=True);p.add_argument('--worker',type=int,default=0);a=p.parse_args();root=Path(a.root).resolve()
    if a.mode=='prepare':prepare(root)
    elif a.mode=='worker':worker(root,a.worker)
    else:print(json.dumps(summarize(root),indent=2))
