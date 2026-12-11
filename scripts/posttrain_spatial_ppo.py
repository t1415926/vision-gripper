"""Reproducible online residual PPO for the spatial-v2 ResNet50 expert.

All commands require a new output directory. No implicit full training or promotion.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time
import traceback
import uuid
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
# Match the repository pinned source dependency without modifying the environment.
os.sys.path.insert(0,str(ROOT))
os.sys.path.insert(0,str(ROOT/".local/smolvla-deps/lerobot-9f45b7b37cc4b33f8ecdb503aa4d209370bd528d/src"))

def read(p):return json.loads(Path(p).read_text())
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False))
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def new_root(path):
    p=Path(path).resolve();p.mkdir(parents=True,exist_ok=False);return p

def provenance(root,cfg):
    from dataclasses import asdict
    from vision_arm.rl.reward import RewardConfig
    reward=RewardConfig(**dict(cfg['reward'],gamma=cfg['gamma']))
    from vision_arm.rl.single_grasp import contract
    save(root/'config.json',dict(cfg,reward=asdict(reward),single_grasp=contract(cfg.get('single_grasp'))))
    paths=list((ROOT/'vision_arm').rglob('*.py'))+[Path(__file__).resolve()]
    save(root/'provenance.json',dict(git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True),
        source_sha256={str(p.relative_to(ROOT)):digest(p) for p in paths},
        expert_sha256={p.name:digest(p) for p in Path(cfg['checkpoint']).iterdir() if p.is_file() and p.name!='trainer_state.pt'},
        python=subprocess.check_output([os.sys.executable,'--version'],text=True).strip(),
        package_versions=subprocess.check_output([os.sys.executable,'-m','pip','freeze'],text=True).splitlines(),
        timing_mode='synchronous simulation pauses during inference; simulated results only',
        action='OSC_POSE delta base; translations clipped [-1,1], rotations [-1,1], gripper sign',
        policy_inputs=['wrist_rgb','target_mask','joint_pos','gripper_qpos']))

def prepare(args,cfg):
    import h5py
    from vision_arm.rl.evaluation import FAMILIES
    from scripts.collect_spatial_v2 import candidate
    root=new_root(args.output);m=read(cfg['baseline_manifest'])
    if str(Path(m['checkpoint']).resolve())!=str(Path(cfg['checkpoint']).resolve()):raise ValueError('Baseline checkpoint mismatch')
    if digest(Path(cfg['checkpoint'])/'model.safetensors')!=m['checkpoint_model_sha256']:raise ValueError('Expert hash mismatch')
    fixed=m['cases'];pools={'train':[],'validation':[]}
    teacher_manifest=read(Path(cfg['checkpoint']).parents[1]/'manifest.json')
    # Select prequalified, independently initialized spatial scenes only, no test use.
    for split,key in [('train','train'),('val','validation')]:
        counts={f:0 for f in FAMILIES}
        for e in teacher_manifest['episodes']:
            if e['split']!=split or 'spatial-v2' not in e['path']:continue
            family=next((f for f in FAMILIES if '/'+f+'-' in e['path']),None)
            limit=32 if key=='train' else max(20,cfg['validation_per_family'])
            if family is None or counts[family]>=limit:continue
            with h5py.File(e['path']) as f:scene=json.loads(f.attrs['metadata_json'])['config']
            if not scene.get('spatial'):continue
            pools[key].append(dict(id=e['episode_id'],family=family,config=scene));counts[family]+=1
            if min(counts.values())>=limit:break
        if min(counts.values())<1:raise ValueError('No qualified spatial scenes for '+key)
    # Reserve a never-trained high-index seed suite; invalid physical resets are errors,
    # never silently replaced or omitted from promotion denominators.
    fixed_groups={c['group'] for c in fixed};fresh=[]
    for family in FAMILIES:
        i=1000000;n=0
        while n<args.fresh_per_family:
            c=candidate(family,i);i+=1
            if c['split']=='test' and c['group'] not in fixed_groups:
                fresh.append(c);n+=1
    save(root/'cases.json',dict(fixed=fixed,fresh=fresh,**pools))
    provenance(root,cfg)
    old=[]
    for p in (Path(cfg['baseline_manifest']).parent/'runs').glob('*/result.json'):
        r=read(p)
        if r['success']:old.append(r['steps'])
    from vision_arm.rl.reward import RewardConfig
    rc=RewardConfig(**cfg['reward'])
    save(root/'time-calibration.json',dict(successes=len(old),mean_steps=float(np.mean(old)),
        c_time=rc.c_time,success_reward=rc.success,expected_cost=float(np.mean(old))*rc.c_time,
        fraction_of_success_reward=float(np.mean(old))*rc.c_time/rc.success,
        target_fraction=[.1,.3],source=str(Path(cfg['baseline_manifest']).parent)))
    print(root,flush=True)

def effective_reward(cfg):
    from dataclasses import asdict
    from vision_arm.rl.reward import RewardConfig
    if 'gamma' in cfg['reward'] and cfg['reward']['gamma']!=cfg['gamma']:raise ValueError('PPO/reward gamma mismatch')
    return asdict(RewardConfig(**dict(cfg['reward'],gamma=cfg['gamma'])))

def benchmark(args,cfg):
    from vision_arm.rl.workers import Workers
    root=new_root(args.output);cases=read(Path(args.cases)/'cases.json')['train'];results=[]
    provenance(root,cfg)
    for n in args.worker_counts:
        start=time.perf_counter()
        cpu_before=os.times().children_user+os.times().children_system
        with Workers(n,cfg.get('sim_gpus',cfg['egl_gpu'])) as workers:
            for i in range(n):workers.send(i,'reset',(cases[i%len(cases)]['config'],str(root/f'w{n}-{i}'),effective_reward(cfg),cfg.get('timeout_bootstrap',True),cfg.get('single_grasp')))
            observations=[workers.receive(i) for i in range(n)]
            init=time.perf_counter()-start;begin=time.perf_counter();count=0;samples=[]
            for _ in range(args.benchmark_steps):
                for i in range(n):workers.send(i,'step',np.array([0,0,0,0,0,0,-1],np.float32))
                for i in range(n):
                    o,r,t,tr,info=workers.receive(i);count+=1
                    if t or tr:workers.send(i,'repeat');workers.receive(i)
                if count%(n*10)==0:
                    samples.append(subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader'],text=True))
            seconds=time.perf_counter()-begin
        child_cpu=os.times().children_user+os.times().children_system-cpu_before
        results.append(dict(workers=n,steps=count,seconds=seconds,control_steps_per_second=count/seconds,
            init_seconds=init,child_cpu_seconds_including_init=child_cpu,cpu_cores_average_including_init=child_cpu/(time.perf_counter()-start),gpu_samples=samples))
        save(root/'benchmark.json',dict(results=results,recommended_workers=max(results,key=lambda x:x['control_steps_per_second'])['workers'],
            sim_gpus=cfg.get('sim_gpus',[cfg['egl_gpu']]),scope='environment step including rendering/reward/logging, no expert inference; shared machine snapshot'))
        print(json.dumps(results[-1]),flush=True)

def seed_all(seed):
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True,warn_only=False)

def teacher(cfg):
    if cfg.get('inference_gpus'):
        from vision_arm.rl.multigpu import ExpertPool
        return ExpertPool(cfg)
    from vision_arm.rl.ppo import ExpertFeatures
    return ExpertFeatures(cfg['checkpoint'],cfg['device'],cfg['num_steps'],cfg['noise_seed'])

def make_policy(cfg,expert):
    from vision_arm.rl.ppo import policy_from_config
    return policy_from_config(cfg,expert.projection,expert=expert).to(cfg['device'])

def checkpoint(path,policy,optimizer,cfg,step,stage,extra=None):
    import torch
    # Never replace an existing checkpoint; COMPLETE appears only after full save.
    path=Path(path);path.mkdir(exist_ok=False)
    torch.save(dict(policy=policy.state_dict(),optimizer=optimizer.state_dict(),config=cfg,update=step,stage=stage,
        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=np.random.get_state(),
        python_rng=random.getstate(),normalization=expert_stats(cfg),extra=extra),path/'state.pt')
    if hasattr(policy,'flow_policy'):
        # Standalone original architecture, usable without PPO/Critic/residual heads.
        import shutil
        exported=path/'actor-export';exported.mkdir()
        policy.flow_policy.save_pretrained(exported)
        torch.save(expert_stats(cfg),exported/'normalization_stats.pt')
        manifest=Path(cfg['checkpoint']).parent.parent/'manifest.json'
        target_manifest=path.parent/'manifest.json'
        if not target_manifest.exists():shutil.copyfile(manifest,target_manifest)
        save(exported/'rl-finetune.json',dict(actor_version=cfg['actor_version'],
            source_checkpoint=cfg['checkpoint'],update=step,vision_learning_rate=cfg['vision_learning_rate'],
            action_distribution_version=cfg.get('action_distribution_version'),
            single_grasp=cfg.get('single_grasp'),action_decoder='original Flow Matching, no residual decoder',flow_precision=cfg.get('flow_precision','bf16'),simulation_only=True))
        (exported/'COMPLETE').touch()
    (path/'COMPLETE').touch()

def expert_stats(cfg):
    import torch
    return torch.load(Path(cfg['checkpoint'])/'normalization_stats.pt',weights_only=True,map_location='cpu')

def eval_cases(root,cases,cfg,expert,policy=None):
    import torch
    from vision_arm.rl.env import PhysicalEnv
    from vision_arm.rl.evaluation import summarize
    from vision_arm.rl.reward import RewardConfig
    root.mkdir(parents=True,exist_ok=False);rows=[]
    save(root/'rows.json',rows)  # Empty parallel validation shards are valid.
    for index,case in enumerate(cases):
        env=None
        try:
            env=PhysicalEnv(case['config'],root/f'{index:04d}-{case["id"]}',RewardConfig(**effective_reward(cfg)),timeout_bootstrap=cfg.get('timeout_bootstrap',True),single_grasp=cfg.get('single_grasp'))
            o=env.reset();expert.adapter.reset()
            if hasattr(expert.adapter,'verify_execution'):expert.adapter.verify_execution(env)
            from vision_arm.rl.history_critic import HISTORY_VERSIONS,ObservationHistory
            history=ObservationHistory(cfg,env.backend.config.max_steps) if cfg.get('critic_version') in HISTORY_VERSIONS and policy is not None else None
            last_executed_action=np.zeros(7,np.float32)
            regression=None;baseline_folder=Path(cfg['baseline_manifest']).parent/'runs'/case['id']
            if policy is None and cfg['noise_seed']==200000 and (baseline_folder/'result.json').exists():
                old=np.load(baseline_folder/'observations/000000.npz')
                regression=dict(initial_equal=all(np.array_equal(old[k],getattr(o,k)) for k in ('rgb','mask','state')),action_max_abs=0.,action_count=0)
            while True:
                if policy is None:
                    chunk,_=expert.adapter.predict(o,cfg['noise_seed']+o.step)
                    chunk=chunk[:cfg['execute_steps']]
                    if not hasattr(expert.adapter,'executed_action'):chunk=np.clip(chunk,-1,1)
                else:
                    feature,base=expert.encode(o,cfg['execute_steps'])
                    from vision_arm.rl.ppo import IndependentResidualPolicy,critic_observation
                    kw={'critic_extra':critic_observation(o,env.backend.config.max_steps,cfg['device'])[None]} if isinstance(policy,IndependentResidualPolicy) else {}
                    if history is not None:kw['critic_extra']=torch.from_numpy(history.push(o,feature,last_executed_action)).to(cfg['device'])[None]
                    if hasattr(policy,'flow_policy'):
                        kw['actor_observation']=policy.observation_batch([o],cfg['device'])
                        if cfg.get('action_distribution_version'):
                            kw['actor_observation']['gripper_locked']=torch.tensor([env.single_grasp.closure_locked],device=cfg['device'])
                    with torch.no_grad():chunk=policy.act(feature[None],base[None],True,**kw)[0][0].cpu().numpy()
                for action in chunk:
                    if policy is None and hasattr(expert.adapter,'executed_action'):
                        action=expert.adapter.executed_action(o,action)
                    if regression is not None:
                        old_action=baseline_folder/'actions'/f'{o.step:06d}.npz'
                        if old_action.exists():
                            expected=np.load(old_action)['executed'];applied=np.asarray(action,np.float32).copy();applied[6]=np.sign(applied[6])
                            regression['action_max_abs']=max(regression['action_max_abs'],float(np.max(np.abs(expected-applied))))
                            regression['action_count']+=1
                    o,r,term,trunc,info=env.step(action)
                    last_executed_action=np.asarray(info['action'],np.float32)
                    if term or trunc:rows.append(dict(info['episode'],id=case['id']));break
                if term or trunc:break
            if regression is not None:
                old_result=read(baseline_folder/'result.json')
                regression['reason_equal']=old_result['reason']==rows[-1]['reason']
                regression['steps_equal']=old_result['steps']==rows[-1]['steps']
                save(env.folder/'baseline-regression.json',regression)
        except Exception as exc:
            (root/f'{index:04d}-error.txt').write_text(traceback.format_exc())
            rows.append(dict(id=case['id'],family=case['family'],success=False,reason='environment_or_policy_error',
                error=f'{type(exc).__name__}: {exc}',physical_audit=False,steps=0,sim_seconds=0.,reward_parts={},
                full_mask_visible=False,tracking_error_m=None,collisions=0))
        finally:
            if env:env.close()
        save(root/'rows.json',rows)
        print(json.dumps(dict(case=case['id'],reason=rows[-1]['reason'],steps=rows[-1]['steps'])),flush=True)
    report=summarize(rows)
    report['case_digest']=hashlib.sha256(json.dumps(cases,sort_keys=True).encode()).hexdigest()
    from vision_arm.rl.single_grasp import contract
    report['evaluation_contract']=dict({k:cfg[k] for k in ('noise_seed','num_steps','execute_steps')},single_grasp=contract(cfg.get('single_grasp')))
    report['expert_sha256']=digest(Path(cfg['checkpoint'])/'model.safetensors')
    save(root/'summary.json',report);return report

def evaluate(args,cfg):
    import torch
    root=new_root(args.output);seed_all(cfg['seed']);provenance(root,cfg);expert=teacher(cfg)
    try:
        policy=None
        if args.resume:
            state=torch.load(Path(args.resume)/'state.pt',map_location=cfg['device'],weights_only=False)
            if any(state['config'][k]!=cfg[k] for k in ('checkpoint','execute_steps')):raise ValueError('Evaluation checkpoint/action contract mismatch')
            save(root/'training-config.json',state['config'])
            policy=make_policy(dict(cfg,**{k:v for k,v in state['config'].items() if k in ('critic_version','actor_version','vision_unfreeze_blocks','flow_unfreeze_layers','flow_gradient_checkpointing','flow_precision','critic_history_length','critic_history_reference_period','critic_history_rate_clip','critic_gru_burn_in','action_distribution_version','kl_estimator')}),expert);policy.load_state_dict(state['policy']);policy.eval()
        cases=read(Path(args.cases)/'cases.json')[args.suite]
        if args.case_id:cases=[c for c in cases if c['id']==args.case_id]
        if args.limit:
            # Balanced pilot: one/few per family, same ordered cases on repeated runs.
            families=('tilted','side','geometry','intercept')
            grouped={f:[c for c in cases if c['family']==f] for f in families}
            cases=[grouped[f][j] for j in range(args.limit) for f in families if j<len(grouped[f])]
        save(root/'cases.json',cases)
        eval_cases(root/'evaluation',cases,cfg,expert,policy)
    finally:expert.close()

def curriculum_scene(case,stage):
    c=copy.deepcopy(case['config'])
    if stage<2:
        c['suspension']['motion_type']='hover';c['suspension']['speed_mps']=0.
        c['spatial']['distractor_motion']='hover'
    if stage==0:
        # Existing spatial simulator requires two bodies. Stage 1 has one designated
        # target and a stationary distractor; true one-body spatial reset is unsupported.
        c['suspension']['origin_orientation']=[1.,0.,0.,0.]
        c['suspension']['background_style']='original'
    if stage==2:c['suspension']['speed_mps']=min(c['suspension']['speed_mps'],.01)
    return c

def train(args,cfg):
    from vision_arm.rl.history_critic import HISTORY_VERSIONS
    if cfg.get('critic_version') in HISTORY_VERSIONS and not cfg.get('collector_gpus'):
        raise ValueError('History critic requires process collectors with causal temporal fields')
    if cfg.get('critic_version')=='independent-mask-time-v1' and not cfg.get('collector_gpus'):
        raise ValueError('Independent critic training requires process collectors')
    if cfg.get('collector_gpus'):
        from vision_arm.rl.collector_train import train as collector_train
        return collector_train(args,cfg)
    import torch
    from vision_arm.rl.ppo import gae,update
    from vision_arm.rl.multigpu import encode_many,encode_one
    from vision_arm.rl.monitor import Monitor
    from vision_arm.rl.workers import Workers
    from vision_arm.rl.evaluation import advance
    if args.updates<1:raise ValueError('updates must be positive')
    if not args.benchmark_report:raise ValueError('Measure throughput first with benchmark; pass --benchmark-report')
    measured=read(args.benchmark_report)
    if cfg['workers'] not in [r['workers'] for r in measured['results']]:raise ValueError('Worker count has not been measured')
    if measured.get('sim_gpus',[cfg['egl_gpu']])!=cfg.get('sim_gpus',[cfg['egl_gpu']]):raise ValueError('Benchmark GPU mapping differs')
    root=new_root(args.output);seed_all(cfg['seed']);provenance(root,cfg)
    monitor=Monitor(root,cfg)
    pools=read(Path(args.cases)/'cases.json');save(root/'cases.json',pools);save(root/'benchmark.json',measured)
    expert=teacher(cfg);policy=make_policy(cfg,expert);optimizer=torch.optim.Adam(policy.parameters(),lr=cfg['learning_rate'])
    stage=cfg['stage'];first=0;best_validation=-1.;episode_counter=0;start=time.perf_counter();current_cases=[];saved=None
    if args.resume:
        saved=torch.load(Path(args.resume)/'state.pt',map_location=cfg['device'],weights_only=False)
        from vision_arm.rl.resume import validate_resume_config
        validate_resume_config(saved['config'],cfg)
        save(root/'resume.json',dict(source=str(Path(args.resume).resolve()),runtime_changes={k:dict(old=saved['config'].get(k),new=v) for k,v in cfg.items() if saved['config'].get(k)!=v}))
        policy.load_state_dict(saved['policy']);optimizer.load_state_dict(saved['optimizer']);stage=saved['stage'];first=saved['update']
        episode_counter=saved['extra']['episode_counter'];best_validation=saved['extra']['best_validation'];current_cases=list(saved['extra']['current_cases'])
        current_cases=current_cases[:cfg['workers']]
        while len(current_cases)<cfg['workers']:
            family=('tilted','side','geometry','intercept')[episode_counter%4];episode_counter+=1
            current_cases.append(random.Random(cfg['seed']+episode_counter).choice([r for r in pools['train'] if r['family']==family]))
        random.setstate(saved['python_rng']);np.random.set_state(saved['numpy_rng']);torch.set_rng_state(saved['torch_rng'].cpu());torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
    log=(root/'updates.jsonl').open('x');episodes=(root/'episodes.jsonl').open('x')
    # Resume happens at reset boundaries only; workers never restore a partial episode.
    def next_case(i):
        nonlocal episode_counter
        family=('tilted','side','geometry','intercept')[episode_counter%4];episode_counter+=1
        group=[r for r in pools['train'] if r['family']==family]
        return random.choice(group)
    try:
        with Workers(cfg['workers'],cfg.get('sim_gpus',cfg['egl_gpu'])) as workers:
            observations=[]
            for i in range(cfg['workers']):
                case=current_cases[i] if saved else next_case(i)
                if not saved:current_cases.append(case)
                workers.send(i,'reset',(curriculum_scene(case,stage),str(root/f'rollout-{episode_counter:06d}-w{i}'),effective_reward(cfg),cfg.get('timeout_bootstrap',True),cfg.get('single_grasp')))
                observations.append(workers.receive(i))
            cache=encode_many(expert,observations,cfg['execute_steps']);total_steps=saved['extra'].get('total_control_steps',0) if saved else 0
            if saved and not total_steps:
                history=Path(args.resume).parent/'updates.jsonl'
                if history.exists():
                    total_steps=next((r['total_control_steps'] for r in map(json.loads,history.read_text().splitlines()) if r['update']==first),0)
            for iteration in range(first+1,first+args.updates+1):
                policy.projection.requires_grad_(cfg['unfreeze_projection_update']>=0 and iteration>=cfg['unfreeze_projection_update'])
                buffers=[[] for _ in observations];begin=time.perf_counter();reward_parts={}
                monitor.status('sampling',update=iteration,stage=stage,total_control_steps=total_steps)
                for _ in range(cfg['rollout_decisions']):
                    choices=[]
                    for feature,base in cache:
                        with torch.no_grad():a,z,lp,v=policy.act(feature[None],base[None])
                        choices.append((a[0].cpu().numpy(),z[0],lp[0],v[0]))
                    rewards=np.zeros(len(cache));durations=np.zeros(len(cache),int);terminal=[False]*len(cache);truncated=[False]*len(cache)
                    for j in range(cfg['execute_steps']):
                        active=[i for i in range(len(cache)) if not (terminal[i] or truncated[i])]
                        for i in active:workers.send(i,'step',choices[i][0][j])
                        for i in active:
                            o,r,t,tr,info=workers.receive(i);observations[i]=o
                            for key,val in info['parts'].items():reward_parts.setdefault(key,[]).append(val)
                            rewards[i]+=cfg['gamma']**j*r;durations[i]+=1;total_steps+=1
                            terminal[i]=t;truncated[i]=tr
                            if t or tr:
                                episodes.write(json.dumps(dict(info['episode'],update=iteration))+'\n');episodes.flush()
                                monitor.episode(info['episode'],total_steps)
                    next_cache=encode_many(expert,observations,cfg['execute_steps'])
                    for i,((feature,base),choice) in enumerate(zip(cache,choices)):
                        with torch.no_grad():nv=policy(next_cache[i][0][None],next_cache[i][1][None])[1][0]
                        buffers[i].append(dict(feature=feature,expert=base,latent=choice[1],logp=choice[2],value=choice[3],
                            reward=rewards[i],next_value=nv.item(),terminated=terminal[i],truncated=truncated[i],duration=durations[i]))
                        if terminal[i] or truncated[i]:
                            case=next_case(i);current_cases[i]=case;workers.send(i,'reset',(curriculum_scene(case,stage),str(root/f'rollout-{episode_counter:06d}-w{i}'),effective_reward(cfg),cfg.get('timeout_bootstrap',True),cfg.get('single_grasp')))
                            observations[i]=workers.receive(i);next_cache[i]=encode_one(expert,i,observations[i],cfg['execute_steps'])
                    cache=next_cache
                    monitor.status('sampling',update=iteration,stage=stage,total_control_steps=total_steps,decision=_+1)
                joined=[]
                for rows in buffers:
                    adv,ret=gae([r['reward'] for r in rows],[r['value'].item() for r in rows],[r['next_value'] for r in rows],
                        [r['terminated'] for r in rows],[r['truncated'] for r in rows],[r['duration'] for r in rows],cfg['gamma'],cfg['gae_lambda'])
                    for r,a,t in zip(rows,adv,ret):r.update(advantage=float(a),**{'return':float(t)});joined.append(r)
                batch={k:torch.stack([r[k] for r in joined]).detach() for k in ('feature','expert','latent','logp','value')}
                for k in ('advantage','return'):batch[k]=torch.tensor([r[k] for r in joined],device=cfg['device'],dtype=torch.float32)
                metrics=update(policy,optimizer,batch,cfg)
                metrics.update(update=iteration,stage=stage,total_control_steps=total_steps,
                    control_steps_per_second=sum(r['duration'] for r in joined)/(time.perf_counter()-begin),
                    projection_unfrozen=policy.projection.weight.requires_grad)
                # Save only at administrative reset boundaries, making RNG resume reproducible.
                for i in range(len(cache)):
                    case=next_case(i);current_cases[i]=case
                    workers.send(i,'reset',(curriculum_scene(case,stage),str(root/f'rollout-{episode_counter:06d}-w{i}'),effective_reward(cfg),cfg.get('timeout_bootstrap',True),cfg.get('single_grasp')))
                observations=[workers.receive(i) for i in range(len(cache))]
                cache=encode_many(expert,observations,cfg['execute_steps'])
                monitor.update(metrics,total_steps,policy,batch,optimizer,reward_parts)
                is_validation=iteration%cfg['validation_every']==0
                if is_validation:
                    monitor.status('validating',update=iteration,total_control_steps=total_steps)
                    selected=[r for f in ('tilted','side','geometry','intercept') for r in [c for c in pools['validation'] if c['family']==f][:cfg['validation_per_family']]]
                    report=eval_cases(root/f'validation-{iteration:06d}',selected,cfg,expert,policy)
                    monitor.validation(report,total_steps,stage)
                    rates=[report['groups'][f]['rate'] for f in ('tilted','side','geometry','intercept')]
                    score=min(rates) if all(v is not None for v in rates) else -1.
                    if report['physical_audit'] and score>best_validation:
                        best_validation=score;save(root/'best-validation.json',dict(checkpoint=str(root/f'checkpoint-{iteration:06d}'),score=score,production_promoted=False))
                    new_stage=advance(stage,report,cfg['curriculum_success_threshold'],cfg['validation_per_family'])
                    if new_stage!=stage:
                        stage=new_stage
                        for i in range(len(cache)):
                            case=next_case(i);current_cases[i]=case;workers.send(i,'reset',(curriculum_scene(case,stage),str(root/f'rollout-{episode_counter:06d}-w{i}'),effective_reward(cfg),cfg.get('timeout_bootstrap',True),cfg.get('single_grasp')))
                            observations[i]=workers.receive(i)
                        cache=encode_many(expert,observations,cfg['execute_steps'])
                should_stop=(root/'STOP').exists() or time.perf_counter()-start>=cfg.get('max_hours',1e6)*3600
                if iteration%cfg.get('checkpoint_every',1)==0 or is_validation or should_stop or iteration==first+args.updates:
                    checkpoint(root/f'checkpoint-{iteration:06d}',policy,optimizer,cfg,iteration,stage,
                        dict(episode_counter=episode_counter,best_validation=best_validation,current_cases=current_cases,total_control_steps=total_steps))
                    reloaded=torch.load(root/f'checkpoint-{iteration:06d}'/'state.pt',map_location=cfg['device'],weights_only=False)
                    assert all(torch.equal(v,reloaded['policy'][k]) for k,v in policy.state_dict().items())
                log.write(json.dumps(metrics,allow_nan=False)+'\n');log.flush();print(json.dumps(metrics),flush=True)
                monitor.status('training',**metrics)
                if should_stop:break
            monitor.status('completed',update=iteration,total_control_steps=total_steps)
            save(root/'result.json',dict(updates=iteration-first,control_steps=total_steps,seconds=time.perf_counter()-start,
                formal_training=cfg.get('run_kind')=='training',production_promoted=False,continuation='New output directory; resume restarts the same scene at checkpoint boundary'))
    except BaseException as exc:
        monitor.status('failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:log.close();episodes.close();expert.close();monitor.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','benchmark','train','evaluate','promote'])
    p.add_argument('--config',default='configs/rl/spatial_residual_ppo.json');p.add_argument('--output',required=True);p.add_argument('--cases')
    p.add_argument('--fresh-per-family',type=int,default=50);p.add_argument('--worker-counts',type=int,nargs='+',default=[1,2])
    p.add_argument('--benchmark-steps',type=int,default=40);p.add_argument('--benchmark-report');p.add_argument('--updates',type=int,default=2)
    p.add_argument('--resume');p.add_argument('--suite',choices=['fixed','fresh','validation'],default='fixed')
    p.add_argument('--limit',type=int,help='Pilot count PER FAMILY; omit for complete suite')
    p.add_argument('--baseline-fixed');p.add_argument('--baseline-fresh');p.add_argument('--candidate-fixed');p.add_argument('--candidate-fresh')
    p.add_argument("--case-id")
    args=p.parse_args();cfg=read(args.config)
    from vision_arm.rl.single_grasp import contract
    cfg['single_grasp']=contract(cfg.get('single_grasp'))
    os.environ['MUJOCO_EGL_DEVICE_ID']=str(cfg['egl_gpu']);os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    if cfg['execute_steps']<1 or cfg['execute_steps']>50:raise ValueError('execute_steps')
    effective_reward(cfg)
    if args.mode=='promote':
        from vision_arm.rl.evaluation import promote
        root=new_root(args.output)
        b={k:read(v) for k,v in [('fixed',args.baseline_fixed),('fresh',args.baseline_fresh)] if v}
        c={k:read(v) for k,v in [('fixed',args.candidate_fixed),('fresh',args.candidate_fresh)] if v}
        save(root/'promotion-decision.json',promote(b,c));return
    globals()[args.mode](args,cfg)
if __name__=='__main__':main()
