"""Streaming synchronous executor. One process owns model and simulation."""
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import subprocess
import time
import traceback
import uuid
import numpy as np
from PIL import Image, ImageDraw
from .adapters import REGISTRY, ACTION
from .backends import GraspBackend, MockBackend
from vision_arm.data_generation.motion import MotionConfig, make_profile, SYNC_NOTICE

ROOT = Path(__file__).resolve().parents[2]

def default(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x).__name__)

def save_json(path, data):
    path=Path(path); temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,default=default,allow_nan=False)); temp.replace(path)

def new_run(root):
    folder=Path(root).resolve()/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:12])
    folder.mkdir(parents=True,exist_ok=False)
    return folder

def provenance():
    def git(*args):
        p=subprocess.run(['git',*args],cwd=ROOT,capture_output=True,text=True)
        return p.stdout.strip() if p.returncode==0 else None
    paths=list((ROOT/'vision_arm/direct_action_motion').glob('*.py'))+list((ROOT/'vision_arm/validation').glob('*.*'))+list((ROOT/'vision_arm/smolvla').glob('*.py'))+list((ROOT/'vision_arm/vision_mask_flow').glob('*.py'))+list((ROOT/'vision_arm/data_generation').rglob('*.py'))+[ROOT/'vision_arm/training/wrist_data.py', ROOT/'vision_arm/sim.py',ROOT/'scripts/validate_model.py',ROOT/'scripts/audit_validation_run.py']
    versions={}
    for package in ('numpy','torch','transformers','robosuite','mujoco','Pillow'):
        try: versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: pass
    return dict(commit=git('rev-parse','HEAD'),status=git('status','--porcelain'),
                python=platform.python_version(),packages=versions,
                environment={k:os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES','MUJOCO_GL','MUJOCO_EGL_DEVICE_ID','OMP_NUM_THREADS')},
                files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()})

def validate(c):
    if type(c.get('scene')) is not dict or not isinstance(c['scene'].get('target'),str): raise ValueError('Explicit scene target required')
    motion=MotionConfig.parse(c.get('scene',{}).get('motion'))
    if motion.enabled:
        if c.get('backend')!='grasp': raise ValueError('Motion requires physical grasp backend')
        from vision_arm.data_generation.config import GraspConfig
        GraspConfig(**c['scene'])
    from vision_arm.data_generation.suspension import SuspensionConfig
    suspension=SuspensionConfig.parse(c['scene'].get('suspension'))
    if suspension.enabled:
        if c.get('backend')!='grasp':raise ValueError('Suspension requires physical grasp backend')
        from vision_arm.data_generation.config import GraspConfig
        GraspConfig(**c['scene'])
    if 'preview_duration_s' in c:
        v=c['preview_duration_s']
        if type(v) not in (int,float) or not np.isfinite(v) or not 1<=v<=120: raise ValueError('preview_duration_s must be 1..120')
    if c.get('backend') not in ('mock','grasp'): raise ValueError('Unknown backend')
    if c.get('model',{}).get('adapter') not in REGISTRY: raise ValueError('Unknown registered adapter')
    if c.get('empty_mask_policy') not in ('continue','terminate'): raise ValueError('Explicit empty_mask_policy required')
    for key in ('execute_steps','max_steps','control_hz'):
        if type(c.get(key)) is not int or c[key]<1: raise ValueError(f'Invalid {key}')
    if c['control_hz'] != c['scene'].get('control_hz'): raise ValueError('Control frequency mismatch')
    if c['max_steps'] != c['scene'].get('max_steps'): raise ValueError('Scene horizon mismatch')
    backend_type = GraspBackend if c['backend']=='grasp' else MockBackend
    allowed_inputs = (backend_type.supported_inputs,backend_type.supported_inputs[:-1])
    if c.get('model',{}).get('adapter') == 'direct_action_motion':
        from vision_arm.direct_action_motion.adapter import INPUTS
        if c['backend'] != 'grasp' or c['control_hz'] != 20:
            raise ValueError('Direct motion requires measured grasp observations at 20Hz')
        allowed_inputs = (INPUTS,)
    if c.get('inputs') not in allowed_inputs:
        raise ValueError('Configured inputs are not supported by this backend')
    if type(c.get('noise_seed')) is not int or c['noise_seed']<0: raise ValueError('Invalid noise_seed')
    if type(c.get('warmup_queries',1)) is not int or c.get('warmup_queries',1)<0: raise ValueError('Invalid warmup_queries')

def canvas(o, external, target, ev, status):
    overlay=o.rgb.copy(); selected=o.mask.astype(bool)
    overlay[selected]=(.6*overlay[selected]+.4*np.array([255,120,20])).astype(np.uint8)
    pic=Image.new('RGB',(960,400),(24,24,28))
    for i,arr in enumerate((external,o.rgb,overlay)): pic.paste(Image.fromarray(arr).resize((320,320)),(i*320,72))
    d=ImageDraw.Draw(pic)
    d.text((8,4),f'Target: {target} | step {o.step} | mask pixels {int(o.mask.sum())} | {status}',fill='white')
    d.text((8,22),f'lift {ev["target_dz"]:.4f}m | contact {ev["target_contact"]} | hold {ev["hold_count"]} | success {ev["custom_success"]}',fill='white')
    d.text((8,40),'SYNCHRONOUS: simulation pauses for inference. Video = simulation time.',fill='white')
    d.text((8,56),'External (display only)                  Raw wrist RGB                           Mask overlay (orange)',fill='white')
    return pic

def run(config, folder, *, preview=False, motion_preview=False, replay=None, adapter_factory=None):
    folder=Path(folder).resolve(); folder.mkdir(parents=True,exist_ok=True)
    if (folder/'config.json').exists() or (folder/'result.json').exists():
        raise FileExistsError('Refusing to overwrite an existing run')
    save_json(folder/'config.json',config)
    result=dict(run_id=folder.name,mode='motion_preview' if motion_preview else ('preview' if preview else ('replay' if replay else 'policy')),replay_source=str(Path(replay).resolve()) if replay else None,status='starting',success=False,reason=None,steps=0,
                target=config.get('scene',{}).get('target'),actual_grasped_objects=[],slipped=False,
                first_lost_step=None,first_lost_sim_time=None,max_consecutive_lost=0,
                observation_count=0,visible_observations=0,query_count=0,empty_queries=0,
                pose_clipped_elements=0,gripper_mapped_elements=0,
                timing_mode='synchronous; simulation paused during inference; video uses simulation time')
    result.update(motion=config.get('scene',{}).get('motion',MotionConfig().to_dict()), motion_notice=SYNC_NOTICE, counts_toward_success_rate=not (preview or motion_preview or replay))
    if config.get('scene',{}).get('suspension',{}).get('enabled'):
        from vision_arm.data_generation.suspension import SYNC_NOTICE as SUSPENSION_NOTICE
        result.update(environment_type='suspended_target_grasp',motion_notice=SUSPENSION_NOTICE,
            suspension=config['scene']['suspension'],acceptance_mode='gravity_assisted_teaching' if config['scene']['suspension'].get('gravity_assistance',False) else 'fully_unassisted')
    save_json(folder/'status.json',result)
    external_writer=wrist_writer=None
    adapter=backend=writer=None; lock=None; consecutive=0; timings=[]; queue=[]; last_action=None; last_query=None
    def event(kind,**data):
        with (folder/'events.jsonl').open('a') as f: f.write(json.dumps(dict(event=kind,wall_time=time.time(),**data),default=default,allow_nan=False)+'\n')
    try:
        # Shared lock also covers different output roots and CLI/UI/replay processes.
        lock=open(os.environ.get('VISION_ARM_VALIDATION_LOCK','/tmp/vision-arm-validation.lock'),'a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        validate(config); save_json(folder/'provenance.json',provenance())
        if config['model'].get('checkpoint'):
            cp=Path(config['model']['checkpoint']).resolve()
            hashes={}
            for p in sorted(cp.rglob('*')):
                if p.is_file() and p.name != 'trainer_state.pt':
                    h=hashlib.sha256()
                    with p.open('rb') as f:
                        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
                    hashes[str(p.relative_to(cp))]=h.hexdigest()
            manifest_path=cp.parent.parent/'manifest.json'
            if manifest_path.is_file(): hashes['../../manifest.json']=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            save_json(folder/'checkpoint-files.json',hashes)
        for sub in ('observations','queries','actions','screenshots'): (folder/sub).mkdir(exist_ok=True)
        if not preview and not motion_preview and replay is None:
            adapter=(adapter_factory or REGISTRY[config['model']['adapter']])()
            adapter.load(config['model']); cap=adapter.capabilities(); save_json(folder/'capabilities.json',cap)
            if cap['action'] != ACTION: raise ValueError('Model/controller action semantics incompatible')
            if cap['inputs'] != config['inputs']: raise ValueError('Unsupported model inputs')
            if type(cap.get('chunk_size')) is not int or cap['chunk_size']<1: raise ValueError('Invalid predicted chunk length')
            if not 1<=config['execute_steps']<=cap['chunk_size']: raise ValueError('execute_steps exceeds predicted chunk')
            if config['empty_mask_policy']=='continue' and not cap['empty_mask']:
                raise ValueError('Model does not support continuing with empty masks')
            adapter.reset()
        backend=(GraspBackend if config['backend']=='grasp' else MockBackend)(config,folder)
        identity=backend.reset(folder); save_json(folder/'scene.json',identity)
        result['motion_path']=identity.get('motion_path')
        preview_end=None
        if motion_preview:
            from vision_arm.data_generation.suspension import SuspensionConfig
            spatial=SuspensionConfig.parse(config['scene'].get('suspension'))
            motion=spatial if spatial.enabled else MotionConfig.parse(config['scene'].get('motion'))
            if not motion.enabled: raise ValueError('Motion preview requires motion.enabled=true')
            driver=getattr(getattr(backend,'scene',None),'sim',None)
            driver=getattr(driver,'motion_driver',None)
            profile=driver.profile if driver is not None else make_profile(motion)
            automatic_duration=getattr(profile,'preview_duration',lambda:motion.start_delay_s+5.)()
            if driver is not None and not spatial.enabled and hasattr(profile,'preview_duration'):automatic_duration-=backend.config.settle_steps/backend.config.control_hz
            duration=config.get('preview_duration_s',automatic_duration)
            if duration>120: raise ValueError('Automatic preview exceeds 120s; set explicit preview_duration_s or increase speed')
            preview_end=backend.frame.sim_time+duration
            if config['backend']=='grasp' and config['max_steps'] < backend.frame.step_index+int(np.ceil(duration*config['control_hz'])):
                raise ValueError('Scene max_steps too short for motion preview; increase horizon')
        if replay:
            if not np.array_equal(np.load(folder/'initial-state.npy'),np.load(Path(replay)/'initial-state.npy')):
                raise ValueError('Replay initial simulator state differs')
        if identity['target_identity']['name'] != result['target']: raise ValueError('Selected/evaluation target mismatch')
        if config['backend']=='grasp':
            for k,v in ACTION.items():
                if identity['controller'].get(k)!=v: raise ValueError(f'Controller semantic mismatch: {k}')
        from .video import VideoWriter
        writer=VideoWriter(folder/'rollout.mp4',config['control_hz'])
        if getattr(getattr(backend,'config',None),'suspension',None) is not None and backend.config.suspension.enabled:
            external_writer=VideoWriter(folder/'external.mp4',config['control_hz'])
            wrist_writer=VideoWriter(folder/'wrist.mp4',config['control_hz'])
        result['status']='running'; event('start',identity=identity)
        done=False; replay_errors=[]
        while True:
            begin=time.perf_counter(); o,external=backend.observe(); observe_seconds=time.perf_counter()-begin
            if adapter is not None and hasattr(adapter, 'observe'): adapter.observe(o)
            ev=backend.evaluate(); pixels=int(o.mask.sum()); visible=pixels>0
            result['motion_state']=getattr(backend,'motion_state',lambda:None)()
            result['actual_object_metrics']=getattr(backend,'object_metrics',{})
            result.update(steps=o.step,final_evaluation=ev,slipped=result['slipped'] or ev['slipped'])
            result['observation_count']+=1; result['visible_observations']+=int(visible)
            consecutive=0 if visible else consecutive+1
            result['max_consecutive_lost']=max(result['max_consecutive_lost'],consecutive)
            first_loss=not visible and result['first_lost_step'] is None
            if first_loss: result.update(first_lost_step=o.step,first_lost_sim_time=o.sim_time)
            np.savez_compressed(folder/'observations'/f'{o.step:06}.npz',rgb=o.rgb,mask=o.mask,state=o.state,
                                step=o.step,sim_time=o.sim_time,instruction=o.instruction,
                                **({'eef_pos':o.eef_pos,'eef_quat':o.eef_quat} if getattr(o,'eef_pos',None) is not None else {}))
            if replay:
                with np.load(Path(replay)/'observations'/f'{o.step:06}.npz') as old:
                    if not all(np.array_equal(old[k],v) for k,v in [('rgb',o.rgb),('mask',o.mask),('state',o.state)]): replay_errors.append(o.step)
            reason=None
            if (folder/'CANCEL').exists(): reason='cancelled'
            elif preview: reason='preview'
            elif ev.get('failure_reason'): reason=ev['failure_reason']
            elif motion_preview and o.sim_time>=preview_end: reason='motion_preview_complete'
            elif motion_preview and done: reason='environment_done'
            elif motion_preview: pass
            elif ev['custom_success']: reason='success'
            elif ev['wrong_targets']: reason='wrong_target'
            elif not visible and config['empty_mask_policy']=='terminate': reason='target_lost'
            elif o.step>=config['max_steps']: reason='timeout'
            elif done: reason='environment_done'
            if replay and reason != 'cancelled' and not (Path(replay)/'actions'/f'{o.step:06}.npz').exists(): reason='replay_complete'
            if (replay or result['motion_state'] is not None) and config['backend']=='grasp' and (o.step%20==0 or reason):
                audit=backend.independent_mask_audit(); event('independent_geom_mask',**audit)
                if not audit['equal']: raise ValueError('Independent body geometry mask disagrees')
            render_start=time.perf_counter(); pic=canvas(o,external,result['target'],ev,reason or 'running')
            writer.append_data(np.asarray(pic))
            if external_writer is not None:external_writer.append_data(external);wrist_writer.append_data(o.rgb)
            pic.save(folder/'last-frame.tmp.png'); (folder/'last-frame.tmp.png').replace(folder/'last-frame.png')
            if o.step==0: pic.save(folder/'first-frame.png')
            if first_loss or ev['slipped'] or reason: pic.save(folder/'screenshots'/f'{o.step:06}.png')
            render_seconds=time.perf_counter()-render_start
            event('observation',step=o.step,sim_time=o.sim_time,pixels=pixels,visible_fraction=pixels/o.mask.size,
                  mask_status='visible' if visible else 'not_visible',consecutive_lost=consecutive,
                  motion_state=result['motion_state'],evaluation=ev,object_metrics=result['actual_object_metrics'],observation_seconds=observe_seconds,render_encode_seconds=render_seconds)
            result.update(mask_pixels=pixels,visible_fraction=pixels/o.mask.size,last_action=last_action,last_query=last_query)
            save_json(folder/'status.json',result)
            if reason:
                result.update(reason=reason,success=bool(ev['custom_success']) and reason!='cancelled' and not (preview or motion_preview),actual_grasped_objects=([result['target']] if ev['custom_success'] else [])+ev['wrong_targets'])
                if replay:
                    previous=json.loads((Path(replay)/'result.json').read_text())
                    result['replay_check']=dict(mismatch_steps=replay_errors,final_evaluation_equal=previous.get('final_evaluation')==ev)
                break
            if motion_preview:
                raw=action=np.array([0,0,0,0,0,0,-1.],dtype=np.float32)
            elif replay:
                with np.load(Path(replay)/'actions'/f'{o.step:06}.npz') as saved:
                    if 'applied' in saved and not bool(saved['applied']): raise ValueError('Source action application unconfirmed')
                    raw=saved['raw']; action=saved['executed']
                    if action.shape!=(7,) or not np.isfinite(action).all() or (np.abs(action)>1).any(): raise ValueError('Invalid saved replay action')
            else:
                if not queue:
                    seed=config['noise_seed']+o.step
                    context=backend.execution_context() if hasattr(backend,'execution_context') else None
                    adapter.set_execution_context(context)
                    chunk, timing=adapter.predict(o,seed)
                    np.savez_compressed(folder/'queries'/f'{o.step:06}.npz',raw_chunk=chunk,seed=seed,step=o.step,
                                        **({'motion_increments':adapter.motion} if hasattr(adapter,'motion') else {}))
                    if chunk.shape!=(cap['chunk_size'],7) or not np.isfinite(chunk).all():
                        event('invalid_prediction',step=o.step,shape=list(chunk.shape),nonfinite=int((~np.isfinite(chunk)).sum()))
                        raise ValueError('Nonfinite or incorrectly shaped prediction; raw saved')
                    timings.append(timing); result['query_count']+=1; result['empty_queries']+=int(not visible)
                    last_query=dict(step=o.step,sim_time=o.sim_time,seed=seed,mask_visible=visible,timing=timing)
                    event('query',**last_query); queue=list(chunk[:config['execute_steps']].copy())
                if (folder/'CANCEL').exists():
                    result.update(reason='cancelled',success=False,last_query=last_query)
                    pic=canvas(o,external,result['target'],ev,'cancelled after inference; no further action')
                    pic.save(folder/'last-frame.png'); pic.save(folder/'screenshots'/f'{o.step:06}-cancelled.png')
                    event('cancelled',step=o.step,sim_time=o.sim_time,phase='after_inference')
                    break
                raw=queue.pop(0)
                context=backend.execution_context() if hasattr(backend,'execution_context') else None
                adapter.set_execution_context(context)
                control_raw=adapter.executed_action(o,raw)
                action=np.r_[np.clip(control_raw[:6],-1,1),np.sign(control_raw[6])].astype(np.float32)
            if motion_preview or replay: control_raw=raw
            clipped=int((control_raw[:6]!=action[:6]).sum()); mapped=int(control_raw[6]!=action[6])
            result['pose_clipped_elements']+=clipped; result['gripper_mapped_elements']+=mapped
            np.savez_compressed(folder/'actions'/f'{o.step:06}.npz',raw=raw,executed=action,step=o.step,applied=False)
            event('action',step=o.step,raw=raw,executed=action,clipped=clipped,gripper_mapped=mapped)
            start=time.perf_counter(); done=backend.step(action); last_action=action.tolist()
            simulation_seconds=time.perf_counter()-start
            np.savez_compressed(folder/'actions'/f'{o.step:06}.npz',raw=raw,executed=action,step=o.step,applied=True)
            event('simulation',step=o.step,seconds=simulation_seconds,native_done=done,action_application='confirmed',
                  scope='step including simulator sensor rendering; not pure physics timing')
        result['status']='cancelled' if result['reason']=='cancelled' else 'completed'
        if replay and result['reason'] != 'cancelled' and (result['replay_check']['mismatch_steps'] or not result['replay_check']['final_evaluation_equal']):
            raise ValueError('Replay verification failed; inspect replay_check')
    except BaseException as exc:
        result.update(status='error',reason='error',error=f'{type(exc).__name__}: {exc}')
        if 'segmentation' in str(exc).lower(): event('mask_failure',mask_status='unavailable_or_invalid',error=str(exc))
        (folder/'error.txt').write_text(traceback.format_exc()); event('error',error=result['error'])
    finally:
        for resource in (writer,external_writer,wrist_writer,backend,adapter):
            if resource is not None:
                try: resource.close()
                except Exception as exc: event('cleanup_error',error=str(exc)); result.update(status='error',reason='error')
        warmup=config.get('warmup_queries',1); samples=timings[warmup:]
        result['latency']={k:dict(n=len(samples),p50=float(np.percentile([t[k] for t in samples],50)),p95=float(np.percentile([t[k] for t in samples],95))) for k in (samples[0] if samples else [])}
        result['warmup_queries_excluded']=min(warmup,len(timings))
        result['visibility_denominator']=result['observation_count']
        save_json(folder/'result.json',result); save_json(folder/'status.json',result)
        event('finish',status=result['status'],reason=result['reason'])
        if lock: lock.close()
    return result
