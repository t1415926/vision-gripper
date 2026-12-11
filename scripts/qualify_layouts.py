"""Reset-only all-target visibility qualification with isolated GPU workers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor


def dump(path, data):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2));temp.replace(path)


def worker(manifest, index, output, first_only=False):
    from dataclasses import replace
    from vision_arm.data_generation.config import load_config
    from vision_arm.data_generation.scene import GraspScene
    from vision_arm.data_generation.target_mask import TargetResolver
    from vision_arm.data_generation.visibility import check_masks,check_observation
    source=json.loads(Path(manifest).read_text());entry=source['scenes'][index];spec=entry['spec']
    cfg=load_config('configs/data_generation/'+spec['scene_id']+'.yaml')
    states=spec['splits']['debug']+spec['splits']['train']
    if first_only:states=states[:1]
    rows=[];started=time.monotonic()
    with GraspScene(cfg) as scene:
        for state in states:
            row={'initial_state':state,'seed':spec['initial_seeds'][state]}
            try:
                scene.config=replace(cfg,initial_state=state)
                scene.reset()
                raw=scene.sim._synchronized_observation()
                row['state_sha256']=hashlib.sha256(scene.sim._env.sim.get_state().flatten().tobytes()).hexdigest()
                targets={}
                for target in entry['expert_bindings']:
                    resolver=TargetResolver(scene.sim._env.env,target,scene.sim.generation)
                    views={}
                    for camera in cfg.camera_names:
                        frame=resolver.extract(raw,camera=camera,env=scene.sim._env.env,generation=scene.sim.generation)
                        views[camera]=(frame.mask,frame.mask_valid)
                    targets[target]=check_masks(views)
                row.update(targets=targets,passed=all(x['pass'] for x in targets.values()))
            except Exception as exc:row.update(passed=False,error=f'{type(exc).__name__}: {exc}')
            rows.append(row)
            dump(output,{'scene_id':spec['scene_id'],'complete':False,'rows':rows})
        passed=next((r for r in rows if r['passed']),None)
        ab=[]
        if passed:
            for target in list(entry['expert_bindings'])[:2]:
                scene.config=replace(cfg,initial_state=passed['initial_state'])
                obs=scene.reset(target=target)
                state_hash=hashlib.sha256(scene.sim._env.sim.get_state().flatten().tobytes()).hexdigest()
                report=check_observation(obs)
                ab.append({'target':target,'state_sha256':state_hash,'visibility':report})
                assert state_hash==passed['state_sha256'] and report['pass'], 'A/B reset mismatch'
    result={'scene_id':spec['scene_id'],'complete':True,'rows':rows,'ab_reset':ab,
            'elapsed_seconds':time.monotonic()-started,'gpu':os.environ.get('MUJOCO_EGL_DEVICE_ID')}
    dump(output,result)


def run(manifest,output,first_only=False):
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    source=json.loads(Path(manifest).read_text())
    def slot(gpu):
        for index in range(gpu,len(source['scenes']),4):
            name=source['scenes'][index]['spec']['scene_id'];result=root/(name+'.json')
            if result.exists() and json.loads(result.read_text()).get('complete'):continue
            cmd=[sys.executable,__file__,'worker','--manifest',manifest,'--index',str(index),'--output',str(result)]
            if first_only:cmd.append('--first-only')
            env=os.environ.copy();env['MUJOCO_EGL_DEVICE_ID']=str(gpu)
            with (root/(name+'.log')).open('a') as log:
                code=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
            print(json.dumps({'scene':name,'gpu':gpu,'exit':code,
                'qualified_states':sum(r['passed'] for r in json.loads(result.read_text())['rows']) if result.exists() else 0}),flush=True)
            if code:raise RuntimeError('Worker failed: '+name)
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(slot,range(4)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['run','worker'])
    p.add_argument('--manifest',required=True);p.add_argument('--output',required=True)
    p.add_argument('--index',type=int);p.add_argument('--first-only',action='store_true');a=p.parse_args()
    if a.mode=='worker':worker(a.manifest,a.index,a.output,a.first_only)
    else:run(a.manifest,a.output,a.first_only)
