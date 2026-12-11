"""Single-learner training entry for synchronous process-owned rollout shards."""
import json
import os
import time
from pathlib import Path
import numpy as np


def train(args,cfg):
    import torch
    import scripts.posttrain_spatial_ppo as entry
    from .collectors import Collectors,validate_shards
    from .action_distribution import actor_inputs
    from .ppo import policy_from_config,optimizer_from_config,ExpertFeatures,update
    from .monitor import Monitor
    from .resume import validate_resume_config
    from .evaluation import advance
    from .single_grasp import contract
    cfg=dict(cfg,single_grasp=contract(cfg.get('single_grasp')))
    from .curriculum_mix import weights
    mixture=weights(cfg)
    if args.updates<1:raise ValueError('updates must be positive')
    if not args.benchmark_report:raise ValueError('A measured benchmark report is required')
    measured=entry.read(args.benchmark_report)
    if cfg['workers'] not in [r['workers'] for r in measured['results']]:raise ValueError('Unmeasured worker count')
    devices=cfg['collector_gpus']
    if cfg['workers']%len(devices):raise ValueError('Uneven collector assignment')
    root=entry.new_root(args.output);entry.seed_all(cfg['seed']);entry.provenance(root,cfg)
    entry.save(root/'benchmark.json',measured);pools=entry.read(Path(args.cases)/'cases.json');entry.save(root/'cases.json',pools)
    monitor=Monitor(root,cfg);expert=None;start=time.perf_counter()
    log=(root/'updates.jsonl').open('x');episodes=(root/'episodes.jsonl').open('x')
    try:
        policy=None;optimizer=None
        stage=cfg['stage'];first=0;total_steps=0;best=-1.;sampling_seconds=0.;saved=None
        if args.resume:
            policy=policy_from_config(cfg).to(cfg['device']);optimizer=optimizer_from_config(policy,cfg)
            saved=torch.load(Path(args.resume)/'state.pt',map_location=cfg['device'],weights_only=False)
            validate_resume_config(saved['config'],cfg)
            policy.load_state_dict(saved['policy'])
            semantic_fork=saved['config'].get('action_distribution_version')!=cfg.get('action_distribution_version')
            if not semantic_fork:optimizer.load_state_dict(saved['optimizer'])
            first=saved['update'];stage=saved['stage'];best=saved['extra']['best_validation'];total_steps=saved['extra'].get('total_control_steps',0)
            torch.set_rng_state(saved['torch_rng'].cpu());torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
            entry.save(root/'resume.json',dict(source=str(Path(args.resume).resolve()),
                optimizer_state='reset for changed action likelihood' if semantic_fork else 'resumed',
                runtime_changes={k:dict(old=saved['config'].get(k),new=v) for k,v in cfg.items() if saved['config'].get(k)!=v},
                sampler_rng='seed + policy_version * 100003 + collector_rank * 997; fresh independent reset per version'))
        else:
            expert=ExpertFeatures(cfg['checkpoint'],cfg['device'],cfg['num_steps'],cfg['noise_seed'])
            policy=policy_from_config(cfg,expert.projection,expert=expert).to(cfg['device'])
            optimizer=optimizer_from_config(policy,cfg)
            expert.close();expert=None;torch.cuda.empty_cache()
        initial_steps=total_steps
        monitor.status('starting_collectors',update=first,total_control_steps=total_steps)
        with Collectors(cfg,pools,root) as collectors:
            entry.save(root/'collectors.json',collectors.ready)
            for iteration in range(first+1,first+args.updates+1):
                begin=time.perf_counter();policy.projection.requires_grad_(not hasattr(policy,'flow_policy') and cfg['unfreeze_projection_update']>=0 and iteration>=cfg['unfreeze_projection_update'])
                monitor.status('sampling',update=iteration,total_control_steps=total_steps,collector_pids=[x['pid'] for x in collectors.ready])
                shards,digest=collectors.collect(policy,iteration-1,stage)
                collect_seconds=time.perf_counter()-begin;sampling_seconds+=collect_seconds
                rows=cfg['workers']//len(devices)*cfg['rollout_decisions']
                validate_shards(shards,iteration-1,digest,len(devices),rows)
                batch={key:torch.from_numpy(np.concatenate([r['batch'][key] for r in shards])).to(cfg['device']) for key in shards[0]['batch']}
                monitor.status('verifying_behavior',update=iteration,total_control_steps=total_steps)
                # Verify that rollout likelihoods actually match the one learner policy.
                with torch.no_grad():
                    logps=[];vs=[]
                    for ids in torch.arange(len(batch['feature']),device=cfg['device']).split(cfg['minibatch']):
                        kwargs={'critic_extra':batch['critic_extra'][ids]} if cfg.get('critic_version') else {}
                        if 'actor_rgb' in batch:kwargs['actor_observation']=actor_inputs(batch,ids)
                        dist,values,_=policy(batch['feature'][ids],batch['expert'][ids],**kwargs)
                        logps.append(dist.log_prob(batch['latent'][ids]).sum((-1,-2)));vs.append(values)
                    logp=torch.cat(logps);values=torch.cat(vs)
                    error=(logp-batch['logp']).abs().max().item()
                    value_error=(values-batch['value']).abs().max().item()
                if error>1e-3 or value_error>1e-3:raise ValueError(f'Behavior policy mismatch: logp={error}, value={value_error}')
                nsteps=sum(r['control_steps'] for r in shards);total_steps+=nsteps;parts={}
                for shard in shards:
                    for key,val in shard['reward_parts'].items():parts.setdefault(key,[]).extend(val)
                    for row in shard['episodes']:
                        episodes.write(json.dumps(dict(row,update=iteration,collector=shard['rank']))+'\n');monitor.episode(row,total_steps)
                episodes.flush();monitor.status('updating',update=iteration,total_control_steps=total_steps)
                t=time.perf_counter();metrics=update(policy,optimizer,batch,cfg);update_seconds=time.perf_counter()-t
                metrics.update(update=iteration,stage=stage,total_control_steps=total_steps,
                    control_steps_per_second=nsteps/(time.perf_counter()-begin),sampling_control_steps_per_second=nsteps/collect_seconds,
                    collect_seconds=collect_seconds,ppo_update_seconds=update_seconds,behavior_logp_max_error=error,
                    behavior_value_max_error=value_error,collector_count=len(devices),policy_version=iteration-1,
                    projection_unfrozen=policy.projection.weight.requires_grad)
                if cfg.get('action_distribution_version'):
                    mask=batch['actor_execution_mask']
                    if int(mask.sum().item())!=nsteps:raise ValueError('Executed prefix / simulator step count mismatch')
                    closed=batch['latent'][...,-1]>0
                    previous=torch.cat([torch.zeros_like(closed[:,:1]),closed[:,:-1]],1).cumsum(1).bool()
                    active=(~batch['actor_gripper_locked'][:,None] & ~previous).float()*mask
                    metrics.update(executed_prefix_steps=int(mask.sum().item()),
                        ignored_chunk_steps=int(mask.numel()-mask.sum().item()),
                        gripper_locked_decision_fraction=batch['actor_gripper_locked'].float().mean().item(),
                        stochastic_gripper_control_steps=int(active.sum().item()),
                        gripper_close_fraction_on_active_steps=float((active*closed).sum().item()/max(active.sum().item(),1)))
                for key in shards[0]['timing']:metrics['collector_max_'+key]=max(s['timing'][key] for s in shards)
                entry.save(root/f'rollout-audit-{iteration:06d}.json',dict(policy_version=iteration-1,policy_sha256=digest,
                    collectors=[{k:v for k,v in s.items() if k not in ('batch','episodes','reward_parts')} for s in shards]))
                coverage=[s.get('coverage',{}) for s in shards]
                for level in range(4):
                    monitor.scalar('sampling/stage_'+str(level)+'_resets',sum(c.get('stage_resets',[0]*4)[level] for c in coverage),total_steps)
                for key in ('completed_episodes','resets','continuing_episodes','administrative_cuts'):
                    monitor.scalar('sampling/'+key,sum(c.get(key,0) for c in coverage),total_steps)
                monitor.scalar('sampling/max_active_episode_steps',max(c.get('max_active_episode_steps',0) for c in coverage),total_steps)
                monitor.scalar('sampling/continued_workers',sum(sum(n>0 for n in c.get('continued_from_previous_steps',[])) for c in coverage),total_steps)
                monitor.update(metrics,total_steps,policy,batch,optimizer,parts)
                validation_seconds=0.
                validation_due=(iteration%cfg['validation_every']==0 or (iteration==first+1 and saved is not None and saved['config'].get('run_kind')=='throughput_benchmark')) and cfg.get('run_kind')!='throughput_benchmark'
                if validation_due:
                    monitor.status('validating',update=iteration,total_control_steps=total_steps)
                    selected=[r for f in ('tilted','side','geometry','intercept') for r in [c for c in pools['validation'] if c['family']==f][:cfg['validation_per_family']]]
                    t=time.perf_counter();report=collectors.evaluate(policy,iteration,selected,root/f'validation-{iteration:06d}',cfg);validation_seconds=time.perf_counter()-t
                    monitor.validation(report,total_steps,stage)
                    rates=[report['groups'][f]['rate'] for f in ('tilted','side','geometry','intercept')]
                    score=min(rates) if all(r is not None for r in rates) else -1.
                    if report['physical_audit'] and score>best:
                        best=score;entry.save(root/'best-validation.json',dict(checkpoint=str(root/f'checkpoint-{iteration:06d}'),score=score,production_promoted=False))
                    if mixture is None:stage=advance(stage,report,cfg['curriculum_success_threshold'],cfg['validation_per_family'])
                stop=(root/'STOP').exists() or time.perf_counter()-start>=cfg.get('max_hours',1e6)*3600
                if iteration%cfg.get('checkpoint_every',1)==0 or validation_due or stop or iteration==first+args.updates:
                    path=root/f'checkpoint-{iteration:06d}'
                    entry.checkpoint(path,policy,optimizer,cfg,iteration,stage,dict(episode_counter=0,current_cases=[],best_validation=best,total_control_steps=total_steps,
                        collector_rng='version/rank derived; active physical episodes not serialized',sampler_backend='process_collectors',
                        environment_resume='fresh reset; checkpoint does not serialize MuJoCo state'))
                    reloaded=torch.load(path/'state.pt',map_location=cfg['device'],weights_only=False)
                    if not all(torch.equal(v,reloaded['policy'][k]) for k,v in policy.state_dict().items()):raise ValueError('Checkpoint reload mismatch')
                    checked_optimizer=optimizer_from_config(policy,cfg);checked_optimizer.load_state_dict(reloaded['optimizer'])
                    del checked_optimizer,reloaded
                metrics.update(validation_seconds=validation_seconds,iteration_wall_seconds=time.perf_counter()-begin,
                    end_to_end_control_steps_per_second=(total_steps-initial_steps)/(time.perf_counter()-start))
                for key in ('validation_seconds','iteration_wall_seconds','end_to_end_control_steps_per_second'):monitor.scalar('ppo/'+key,metrics[key],total_steps)
                log.write(json.dumps(metrics,allow_nan=False)+'\n');log.flush();print(json.dumps(metrics),flush=True)
                monitor.status('training',**metrics)
                if stop:break
        entry.save(root/'result.json',dict(updates=iteration-first,control_steps=total_steps,new_control_steps=total_steps-initial_steps,
            seconds=time.perf_counter()-start,sampling_seconds=sampling_seconds,formal_training=cfg.get('run_kind')=='training',production_promoted=False))
        monitor.status('completed',update=iteration,total_control_steps=total_steps)
    except BaseException as exc:
        monitor.status('failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        if expert:expert.close()
        log.close();episodes.close();monitor.close()
