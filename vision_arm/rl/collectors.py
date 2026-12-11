"""Spawned rollout owners and one synchronous PPO learner; no stale-policy reuse."""
import hashlib
import json
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path
import numpy as np


def state_digest(state):
    h=hashlib.sha256()
    for key,value in sorted(state.items()):
        a=np.ascontiguousarray(value)
        h.update(key.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def numpy_state(policy):
    return {k:v.detach().cpu().numpy().copy() for k,v in (policy.rollout_state() if hasattr(policy,'rollout_state') else policy.state_dict()).items()}


def validate_shards(shards,version,digest,expected_count,expected_rows):
    if len(shards)!=expected_count or {r['rank'] for r in shards}!=set(range(expected_count)):
        raise ValueError('Missing or duplicate collector')
    for r in shards:
        if r['version']!=version or r['policy_sha256']!=digest:raise ValueError('Stale or mismatched policy shard')
        if len(r['batch']['logp'])!=expected_rows:raise ValueError('Incomplete rollout')
        if any(not np.isfinite(v).all() for v in r['batch'].values()):raise FloatingPointError('Nonfinite rollout')


def _collector(pipe,rank,gpu,cfg,pools,root):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    os.environ['MUJOCO_EGL_DEVICE_ID']=str(gpu)
    os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
    expert=None
    try:
        import torch
        from scripts.posttrain_spatial_ppo import seed_all,curriculum_scene,effective_reward
        from .ppo import ExpertFeatures,policy_from_config,critic_observation,gae
        from .workers import Workers
        from .history_critic import HISTORY_VERSIONS,ObservationHistory
        device=f'cuda:{gpu}';local_count=cfg['workers']//len(cfg['collector_gpus'])
        seed_all(cfg['seed']+rank)
        expert=ExpertFeatures(cfg['checkpoint'],device,cfg['num_steps'],cfg['noise_seed'])
        policy=policy_from_config(cfg,expert.projection,expert=expert).to(device).eval()
        with Workers(local_count,gpu) as workers:
            observations=[];counter=0;episode_steps=[0]*local_count
            persistent=cfg.get('persistent_episodes',False)
            history_mode=cfg.get('critic_version') in HISTORY_VERSIONS
            histories=[ObservationHistory(cfg,cfg.get('training_max_steps',320)) for _ in range(local_count)] if history_mode else None
            last_actions=[np.zeros(7,np.float32) for _ in range(local_count)]
            gripper_locked=[False]*local_count
            semantic=bool(cfg.get('action_distribution_version'))
            pipe.send((True,dict(ready=True,rank=rank,pid=os.getpid(),gpu=gpu)))
            while True:
                command,payload=pipe.recv()
                if command=='close':break
                if command not in ('collect','evaluate'):raise ValueError(command)
                version=payload['version'];state=payload['state'];digest=state_digest(state)
                if digest!=payload['policy_sha256']:raise ValueError('Broadcast digest mismatch')
                loaded={k:torch.from_numpy(v).to(device) for k,v in state.items()}
                if hasattr(policy,'load_rollout_state'):policy.load_rollout_state(loaded)
                else:policy.load_state_dict(loaded,strict=True)
                if command=='evaluate':
                    from scripts.posttrain_spatial_ppo import eval_cases
                    local_cfg=dict(cfg,device=device,egl_gpu=gpu)
                    folder=Path(payload['output'])/f'collector-{rank:02d}'
                    report=eval_cases(folder,payload['cases'],local_cfg,expert,policy)
                    rows=json.loads((folder/'rows.json').read_text())
                    pipe.send((True,dict(rank=rank,version=version,policy_sha256=digest,rows=rows,indices=payload['indices'],report=report)))
                    continue
                # Seed each rollout from version and rank, allowing checkpoint-boundary replay.
                seed_all(cfg['seed']+version*100003+rank*997)
                rng=np.random.default_rng(cfg['seed']+version*100003+rank*997)
                episodes=[];parts={};steps=0
                continued_steps=list(episode_steps) if observations else [0]*local_count
                resets=0;stage_resets=[0,0,0,0]
                begin=time.perf_counter();timing=dict(reset_seconds=0.,expert_seconds=0.,policy_seconds=0.,sim_seconds=0.)
                def reset(i):
                    nonlocal counter,resets
                    family=('tilted','side','geometry','intercept')[(rank*local_count+i+counter*local_count)%4]
                    candidates=[r for r in pools['train'] if r['family']==family]
                    case=candidates[int(rng.integers(len(candidates)))];counter+=1
                    folder=str(Path(root)/f'collector-{rank:02d}'/f'update-{version:06d}'/f'reset-{counter:06d}-w{i}')
                    from .curriculum_mix import sample_stage
                    sampled_stage=sample_stage(cfg,rng,payload['stage'])
                    stage_resets[sampled_stage]+=1
                    scene=curriculum_scene(case,sampled_stage)
                    Path(folder).parent.mkdir(parents=True,exist_ok=True)
                    Path(folder+'-sampling.json').write_text(json.dumps(dict(case_id=case.get('id'),family=family,stage=sampled_stage,policy_version=version)))
                    if 'training_max_steps' in cfg:scene['max_steps']=cfg['training_max_steps']
                    workers.send(i,'reset',(scene,folder,effective_reward(cfg),cfg.get('timeout_bootstrap',True),cfg.get('single_grasp')))
                    episode_steps[i]=0;resets+=1
                    last_actions[i]=np.zeros(7,np.float32)
                    gripper_locked[i]=False
                    if histories is not None:histories[i].reset()
                t=time.perf_counter()
                if not observations:
                    for i in range(local_count):reset(i)
                    observations=[workers.receive(i) for i in range(local_count)]
                timing['reset_seconds']+=time.perf_counter()-t
                def encode(obs):
                    t=time.perf_counter();result=[expert.encode(o,cfg['execute_steps']) for o in obs]
                    timing['expert_seconds']+=time.perf_counter()-t;return result
                cache=encode(observations);buffers=[[] for _ in cache]
                for decision in range(cfg['rollout_decisions']):
                    features=torch.stack([x[0] for x in cache]);bases=torch.stack([x[1] for x in cache])
                    extra=torch.stack([critic_observation(o,cfg.get('training_max_steps',320),device) for o in observations]) if cfg.get('critic_version') else None
                    if history_mode:
                        extra=torch.from_numpy(np.stack([histories[i].push(o,features[i],last_actions[i]) for i,o in enumerate(observations)])).to(device)
                    kwargs={'critic_extra':extra} if extra is not None else {}
                    actor_obs=policy.observation_batch(observations,device) if hasattr(policy,'flow_policy') else {}
                    if actor_obs:
                        if semantic:actor_obs['gripper_locked']=torch.tensor(gripper_locked,device=device)
                        kwargs['actor_observation']=actor_obs
                    t=time.perf_counter()
                    with torch.no_grad():
                        if semantic:a,z,lp,value,behavior_dist=policy.act(features,bases,return_distribution=True,**kwargs)
                        else:a,z,lp,value=policy.act(features,bases,**kwargs)
                    actions=a.cpu().numpy();timing['policy_seconds']+=time.perf_counter()-t
                    rewards=np.zeros(local_count);durations=np.zeros(local_count,int)
                    term=[False]*local_count;trunc=[False]*local_count;outcomes=[0]*local_count
                    t=time.perf_counter()
                    for j in range(cfg['execute_steps']):
                        active=[i for i in range(local_count) if not(term[i] or trunc[i])]
                        for i in active:workers.send(i,'step',actions[i,j])
                        for i in active:
                            o,r,te,tr,info=workers.receive(i);observations[i]=o;steps+=1;durations[i]+=1;episode_steps[i]+=1
                            if history_mode:last_actions[i]=np.asarray(info['action'],np.float32)
                            if semantic and info['action'][6]>0:gripper_locked[i]=True
                            rewards[i]+=cfg['gamma']**j*r;term[i]=te;trunc[i]=tr
                            for key,val in info['parts'].items():parts.setdefault(key,[]).append(val)
                            if te or tr:
                                episodes.append(info['episode']);outcomes[i]=1 if info['episode']['success'] else (3 if info['episode']['reason']=='timeout' else 2)
                    timing['sim_seconds']+=time.perf_counter()-t
                    if semantic:
                        actor_obs['execution_mask']=(torch.arange(cfg['execute_steps'],device=device)[None,:]<torch.tensor(durations,device=device)[:,None]).float()
                        behavior_dist.execution_mask=actor_obs['execution_mask']
                        lp=behavior_dist.log_prob(z).sum((-1,-2))
                    next_cache=encode(observations)
                    next_kwargs={'critic_extra':torch.stack([critic_observation(o,cfg.get('training_max_steps',320),device) for o in observations])} if cfg.get('critic_version') else {}
                    if history_mode:
                        next_kwargs['critic_extra']=torch.from_numpy(np.stack([histories[i].push(o,next_cache[i][0],last_actions[i]) for i,o in enumerate(observations)])).to(device)
                    if actor_obs:next_kwargs['actor_observation']=policy.observation_batch(observations,device)
                    with torch.no_grad():
                        nf=torch.stack([x[0] for x in next_cache])
                        nv=(policy.critic_value(nf,next_kwargs['critic_extra']) if hasattr(policy,'critic_value') else policy(nf,torch.stack([x[1] for x in next_cache]),**next_kwargs)[1]).cpu().numpy()
                    for i in range(local_count):
                        temporal=dict(next_feature=nf[i],next_critic_extra=next_kwargs['critic_extra'][i],stream=torch.tensor(rank*local_count+i,device=device)) if history_mode else {}
                        behavior=dict(behavior_mean=behavior_dist.mean[i],behavior_scale=behavior_dist.scale[i]) if semantic else {}
                        buffers[i].append(dict(**behavior,**temporal,**{'actor_'+key:val[i] for key,val in actor_obs.items()},**({'critic_extra':extra[i]} if extra is not None else {}),**({'outcome':torch.tensor(outcomes[i],device=device)} if cfg.get('critic_version') else {}),feature=features[i],expert=bases[i],latent=z[i],logp=lp[i],value=value[i],
                            reward=rewards[i],next_value=float(nv[i]),terminated=term[i],truncated=trunc[i],duration=int(durations[i])))
                    ended=[i for i in range(local_count) if term[i] or trunc[i]]
                    if ended:
                        t=time.perf_counter()
                        for i in ended:reset(i)
                        for i in ended:observations[i]=workers.receive(i)
                        timing['reset_seconds']+=time.perf_counter()-t
                        reset_encoded=encode([observations[i] for i in ended])
                        for i,x in zip(ended,reset_encoded):next_cache[i]=x
                    cache=next_cache
                joined=[]
                for rows in buffers:
                    adv,ret=gae([r['reward'] for r in rows],[r['value'].item() for r in rows],[r['next_value'] for r in rows],
                        [r['terminated'] for r in rows],[r['truncated'] for r in rows],[r['duration'] for r in rows],cfg['gamma'],cfg['gae_lambda'])
                    for r,av,rt in zip(rows,adv,ret):r.update(advantage=float(av),**{'return':float(rt)});joined.append(r)
                keys=['feature','expert','latent','logp','value']+(['critic_extra','outcome'] if cfg.get('critic_version') else [])+(['actor_rgb','actor_mask','actor_state','actor_flow_noise'] if actor_obs else [])
                if semantic:keys+=['actor_gripper_locked','actor_execution_mask','behavior_mean','behavior_scale']
                batch={key:torch.stack([r[key] for r in joined]).cpu().numpy() for key in keys}
                for key in ('advantage','return'):batch[key]=np.array([r[key] for r in joined],np.float32)
                if history_mode:
                    for key in ('next_feature','next_critic_extra','stream'):batch[key]=torch.stack([r[key] for r in joined]).cpu().numpy()
                    for key in ('reward','duration','terminated','truncated'):batch[key]=np.asarray([r[key] for r in joined])
                # GAE ends at the rollout boundary using the final-state value.
                # Physical episodes continue, with freshly encoded features under the next policy.
                if not persistent:
                    for i in range(local_count):workers.send(i,'cut')
                    for i in range(local_count):workers.receive(i)
                    observations=[]
                coverage=dict(stage_resets=stage_resets,completed_episodes=len(episodes),resets=resets,
                    continuing_episodes=sum(n>0 for n in episode_steps) if persistent else 0,
                    max_active_episode_steps=max(episode_steps) if persistent else 0,
                    continued_from_previous_steps=continued_steps,
                    administrative_cuts=0 if persistent else local_count)
                pipe.send((True,dict(rank=rank,version=version,policy_sha256=digest,batch=batch,episodes=episodes,
                    reward_parts=parts,coverage=coverage,control_steps=steps,seconds=time.perf_counter()-begin,timing=timing)))
    except BaseException:
        try:pipe.send((False,traceback.format_exc()))
        except (BrokenPipeError,EOFError):pass
    finally:
        if expert:expert.close()
        pipe.close()


class Collectors:
    def __init__(self,cfg,pools,root,_target=_collector):
        devices=cfg['collector_gpus']
        if not devices or cfg['workers']%len(devices):raise ValueError('workers must divide evenly across collectors')
        if cfg['workers']//len(devices)>32:raise ValueError('Too many simulators per collector')
        self.pipes=[];self.processes=[];ctx=mp.get_context('spawn')
        try:
            for rank,gpu in enumerate(devices):
                parent,child=ctx.Pipe();p=ctx.Process(target=_target,args=(child,rank,gpu,cfg,pools,str(root)))
                p.start();child.close();self.pipes.append(parent);self.processes.append(p)
            self.ready=[self.receive(i) for i in range(len(devices))]
        except BaseException:self.close();raise
    def receive(self,index):
        if not self.pipes[index].poll(900):raise TimeoutError('Collector stalled')
        ok,result=self.pipes[index].recv()
        if not ok:raise RuntimeError(result)
        return result
    def collect(self,policy,version,stage):
        state=numpy_state(policy);digest=state_digest(state)
        for pipe in self.pipes:pipe.send(('collect',dict(state=state,policy_sha256=digest,version=version,stage=stage)))
        return [self.receive(i) for i in range(len(self.pipes))],digest
    def evaluate(self,policy,version,cases,output,cfg):
        from .evaluation import summarize
        from scripts.posttrain_spatial_ppo import digest as file_digest
        state=numpy_state(policy);digest=state_digest(state);output=Path(output);output.mkdir(exist_ok=False)
        for rank,pipe in enumerate(self.pipes):
            indices=list(range(rank,len(cases),len(self.pipes)))
            pipe.send(('evaluate',dict(state=state,policy_sha256=digest,version=version,
                cases=[cases[i] for i in indices],indices=indices,output=str(output))))
        indexed=[]
        for rank in range(len(self.pipes)):
            shard=self.receive(rank)
            if shard['rank']!=rank or shard['version']!=version or shard['policy_sha256']!=digest:raise ValueError('Validation policy mismatch')
            if len(shard['indices'])!=len(shard['rows']):raise ValueError('Missing validation cases')
            indexed.extend(zip(shard['indices'],shard['rows']))
        indexed.sort(key=lambda x:x[0])
        if [i for i,r in indexed]!=list(range(len(cases))):raise ValueError('Incomplete validation suite')
        rows=[r for i,r in indexed];report=summarize(rows)
        from .single_grasp import contract
        report.update(case_digest=hashlib.sha256(json.dumps(cases,sort_keys=True).encode()).hexdigest(),
            evaluation_contract=dict({k:cfg[k] for k in ('noise_seed','num_steps','execute_steps')},single_grasp=contract(cfg.get('single_grasp'))),
            expert_sha256=file_digest(Path(cfg['checkpoint'])/'model.safetensors'),policy_version=version,policy_sha256=digest)
        (output/'rows.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
        (output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        return report

    def close(self):
        for pipe in self.pipes:
            try:pipe.send(('close',None))
            except (BrokenPipeError,EOFError,OSError):pass
        for process in self.processes:
            process.join(timeout=15)
            if process.is_alive():process.terminate();process.join()
        for pipe in self.pipes:pipe.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
