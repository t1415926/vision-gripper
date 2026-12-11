#!/usr/bin/env python
"""Audit completed frozen baselines and prepare a new, never-overwritten comparison."""
import argparse
import ast
import collections
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time
import numpy as np
from vision_arm.validation import runner
from vision_arm.validation.comparison import read, digest, config_for, collect_row, report
from vision_arm.direct_action_motion.adapter import INPUTS
from vision_arm.direct_action_motion.motion import MOTION_SPEC


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    root=runner.ROOT;old=args.source.resolve();out=args.output.resolve();cp=args.checkpoint.resolve()
    out.mkdir(parents=True,exist_ok=False)
    for phase in ['smoke','full']:
        for sub in ['runs','records']:(out/phase/sub).mkdir(parents=True)
    frozen=read(old/'manifest.json')
    assert len(frozen['cases'])==2090 and collections.Counter(c['group'] for c in frozen['cases'])=={'static':1371,'dynamic_1':252,'dynamic_3':261,'dynamic_5':206}
    models=dict(frozen['models'])
    models['direct_motion']=dict(adapter='direct_action_motion',checkpoint=str(cp),device='cuda:0',optimized_inference=True)
    inputs={label:['wrist_rgb','target_mask','joint_pos','gripper_qpos'] for label in frozen['models']}
    inputs['direct_motion']=INPUTS
    contracts={}
    for label,model in models.items():
        p=Path(model['checkpoint']);cfg=read(p/'config.json')
        required=['COMPLETE','config.json','model.safetensors','normalization_stats.pt','policy_preprocessor.json','policy_postprocessor.json']
        if label=='direct_motion':required.append('motion-spec.json')
        for name in required:
            if not (p/name).is_file():raise ValueError('Missing checkpoint file: '+str(p/name))
        files={str(f.relative_to(p)):digest(f) for f in p.rglob('*') if f.is_file() and f.name!='trainer_state.pt'}
        training=p.parent.parent/'manifest.json'
        if training.exists():files['../../manifest.json']=digest(training)
        direct=label=='direct_motion'
        if cfg['chunk_size']!=(5 if direct else 50):raise ValueError('Unexpected trained horizon')
        if direct and read(p/'motion-spec.json')!=MOTION_SPEC:raise ValueError('Motion specification mismatch')
        contracts[label]=dict(display_name='直接动作＋末端运动 token（50k，优化推理）' if direct else p.parent.parent.name,
            chunk_size=5 if direct else 50,num_steps=None if direct else 1,generation='single_forward' if direct else 'flow_matching',
            execute_steps=5,control_hz=20,precision='bf16',inputs=inputs[label],checkpoint_files=files,
            additional_observable_history='causal measured eef pose, <=4 observations, reset per episode' if direct else None,
            normalization='own checkpoint normalization_stats.pt and saved preprocessing contract',
            action=runner.ACTION,motion_spec=MOTION_SPEC if direct else None,
            input_equivalence_notice='Different observable information: direct model additionally uses eef history; no object truth or success labels.')
    # Review all changed platform code; exact old source snapshot is preserved as evidence.
    reference=read(old/'runs/case-0000-static50k/provenance.json')
    current=runner.provenance();diffs={}
    with tarfile.open(old/'source-snapshot.tar.gz') as archive:
        for name in ['vision_arm/validation/adapters.py','vision_arm/validation/backends.py','vision_arm/validation/runner.py','vision_arm/validation/web.py']:
            before=archive.extractfile(name).read().decode();after=(root/name).read_text()
            diffs[name]=''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='frozen/'+name,tofile='current/'+name))
            if name.endswith('adapters.py'):
                def flow(text):
                    return ast.dump(next(x for x in ast.parse(text).body if isinstance(x,ast.ClassDef) and x.name=='VisionMaskFlowAdapter'),include_attributes=False)
                assert flow(before)==flow(after),'Flow adapter changed'
    runner.save_json(out/'reviewed-platform-differences.json',dict(differences=diffs,review='Only direct observation/registration/history/output additions and presentation; baseline adapter AST identical; source simulation, acceptance, flow backbone and preprocessing hashes must match each run.'))
    allowed=set(diffs)
    manifest=dict(frozen,cases=frozen['cases'],models=models,model_inputs=inputs,model_contracts=contracts,
        baseline_sources={label:str(old) for label in frozen['models']},reuse_runs={},source_frozen_manifest=str(old/'manifest.json'),
        source_frozen_manifest_sha256=digest(old/'manifest.json'),planned_rollouts=6270,created_at=time.time(),
        frozen_code=current['files'],notice='同步动态仿真未模拟推理期间目标运动；这些 val 已用于训练监控，不是独立未见测试集。新模型额外使用可观测末端位姿历史。共享 GPU 并发延迟不能视为独占推理速度。',
        code_change_review_sha256=digest(out/'reviewed-platform-differences.json'))
    # Explicitly include orchestrator, source checker, UI and preparation code in the freeze.
    for path in ['vision_arm/validation/comparison.py','vision_arm/validation/comparison.html','scripts/prepare_motion_comparison.py']:
        manifest['frozen_code'][path]=digest(root/path)
    runner.save_json(out/'manifest.json',manifest)
    indices=[];seen=set()
    for i,c in enumerate(manifest['cases']):
        if c['group'] not in seen:indices.append(i);seen.add(c['group'])
    runner.save_json(out/'smoke/plan.json',dict(indices=indices,planned=12,reuse=False))
    runner.save_json(out/'full/plan.json',dict(indices=list(range(2090)),planned=6270,reused=4180,new=2090))
    audit=[];rejected=[];profiles=collections.Counter()
    for i,case in enumerate(manifest['cases']):
        initial=None
        for label in frozen['models']:
            folder=old/'runs'/f'case-{i:04d}-{label}'
            config=read(folder/'config.json');expected=config_for(manifest,i,label)
            if config!=expected:raise ValueError('Baseline config differs: '+str(folder))
            result=read(folder/'result.json')
            if result['status']!='completed' or result['reason'] in ('error','cancelled'):raise ValueError('Invalid baseline '+str(folder))
            if read(folder/'checkpoint-files.json')!=contracts[label]['checkpoint_files']:raise ValueError('Checkpoint/normalization differs: '+str(folder))
            source=read(folder/'source-initial-check.json')
            if not source['rgb_equal'] or not source['mask_equal'] or source['state_max_abs']>1e-5 or abs(source['source_time']-source['actual_time'])>1e-6:raise ValueError('Source initial mismatch')
            state=np.load(folder/'initial-state.npy')
            if initial is not None and not np.array_equal(initial,state):raise ValueError('Baseline pair initial states differ')
            initial=state
            provenance=read(folder/'provenance.json')
            if provenance['packages']!=current['packages'] or provenance['python']!=current['python']:raise ValueError('Runtime versions differ')
            reasons=[]
            for path,sha in provenance['files'].items():
                if path.startswith('vision_arm/direct_action_motion/'):
                    continue  # Not imported or used by the baseline policy.
                if path not in allowed and current['files'].get(path)!=sha:
                    reasons.append('Inference/simulation code differs: '+path)
                if path in allowed and sha not in (reference['files'][path],current['files'][path]):
                    reasons.append('Unreviewed platform code variant: '+path)
            profiles[digest(folder/'provenance.json')]+=1
            if (folder/'rollout.mp4').stat().st_size<1000:raise ValueError('Missing baseline video')
            if len(list((folder/'actions').glob('*.npz')))!=result['observation_count']-1:raise ValueError('Incomplete raw actions')
            if len(list((folder/'observations').glob('*.npz')))!=result['observation_count']:raise ValueError('Incomplete observations')
            if len(list((folder/'queries').glob('*.npz')))!=result['query_count']:raise ValueError('Incomplete predictions')
            if reasons:
                rejected.append(dict(case_index=i,model=label,source_run=str(folder),reasons=reasons))
                continue
            manifest['reuse_runs'][f'{i}:{label}']=str(folder)
            row=collect_row(folder,i,label,case,reused=True)
            runner.save_json(out/'full/records'/(folder.name+'.json'),row)
            audit.append(dict(case_index=i,model=label,source_run=str(folder),result_sha256=row['result_sha256'],config_sha256=digest(folder/'config.json'),provenance_sha256=digest(folder/'provenance.json'),source_initial_sha256=digest(folder/'source-initial-check.json'),initial_state_sha256=digest(folder/'initial-state.npy')))
        if i%100==0:print('Audited',i,'of 2090 cases',flush=True)
    runner.save_json(out/'manifest.json',manifest)
    runner.save_json(out/'full/plan.json',dict(indices=list(range(2090)),planned=6270,reused=len(audit),new=6270-len(audit)))
    runner.save_json(out/'reuse-audit.json',dict(passed=True,reused_rollouts=len(audit),rerun_rollouts=len(rejected),rejected=rejected,source=str(old),source_manifest_sha256=digest(old/'manifest.json'),checks=['exact scene/initial/seed/motion/noise/control/acceptance/input/model config','all checkpoint and normalization hashes','exact simulation/acceptance/flow/preprocess code hashes; explicitly reviewed direct-only platform additions','runtime package versions','source RGB/mask/state match','paired complete simulator state equality','all raw observation/action/query counts and video presence'],records=audit))
    # Back up and extend the catalog actually read by the existing web services.
    catalog_path=root/'configs/validation/catalog.json'
    shutil.copy2(catalog_path,out/'catalog-before.json')
    catalog=read(catalog_path);name='direct-action-motion-fusion-50k-optimized'
    if name in catalog['models']:raise ValueError('Catalog model already exists; inspect before changing')
    catalog['models'][name]=models['direct_motion'];catalog.setdefault('model_inputs',{})[name]=INPUTS
    catalog.setdefault('model_contracts',{})[name]=contracts['direct_motion']
    runner.save_json(catalog_path,catalog);runner.save_json(out/'catalog.json',catalog)
    shutil.copyfile(root/'vision_arm/validation/comparison.html',out/'compare.html')
    subprocess.run(['nvidia-smi'],stdout=(out/'gpu-before.txt').open('w'),check=True)
    runner.save_json(out/'preparation.json',dict(passed=True,source_manifest_sha256=digest(old/'manifest.json'),manifest_sha256=digest(out/'manifest.json'),baseline_reused=len(audit),baseline_rerun=len(rejected),smoke_indices=indices,git_commit=current['commit'],catalog=str(catalog_path),provenance=current))
    report(out,'smoke');report(out,'full')
    print('PREPARED',out,flush=True)

if __name__=='__main__':main()
