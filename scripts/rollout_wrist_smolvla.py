"""Actual synchronous model-controlled simulation, with render and independent evaluation."""
import argparse,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'.local/smolvla-deps/lerobot-9f45b7b37cc4b33f8ecdb503aa4d209370bd528d/src'))
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('PYOPENGL_PLATFORM','egl');os.environ.setdefault('MUJOCO_EGL_DEVICE_ID','0');os.environ.setdefault('LIBERO_CONFIG_PATH',str(ROOT/'.local/libero'))
import cv2
import numpy as np
import torch,h5py
import imageio.v2 as imageio
from PIL import Image,ImageDraw
from torch.utils.data import default_collate
from vision_arm.training.wrist_data import CAMERA,digest

def json_default(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);p.add_argument('--cases',nargs='+',default=['target_A','target_B','empty','full']);a=p.parse_args()
 if not set(a.cases)<={'target_A','target_B','empty','full','dropout50','erode5','dilate15','extra_patch'}:raise ValueError('Unknown case')
 cp=Path(a.checkpoint).resolve();out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=False)
 if not (cp/'COMPLETE').exists():raise ValueError('Incomplete checkpoint')
 from vision_arm.smolvla.configuration_mask_smolvla import MaskSmolVLAConfig
 from vision_arm.smolvla.modeling_mask_smolvla import MaskSmolVLAPolicy
 from vision_arm.smolvla.processor_mask_smolvla import make_mask_smolvla_pre_post_processors
 from vision_arm.data_generation.config import GraspConfig
 from vision_arm.data_generation.scene import GraspScene
 from vision_arm.data_generation.layouts import get_layout
 from vision_arm.data_generation.evaluator import GraspEvaluator
 from vision_arm.data_generation.experts.base import read_truth
 m=json.loads((cp.parent.parent/'manifest.json').read_text());ep=next(e for e in m['episodes'] if e['split']=='val' and 'color_primitives' in e['scene'] and e['scene'].endswith('_n3'))
 with h5py.File(ep['path']) as f:meta=json.loads(f.attrs['metadata_json']);reference_rgb=f['observations/wrist_rgb'][0];reference_state=f['observations/joint_pos'][0]
 targets=get_layout(ep['scene'])['targets'];A=meta['config']['target'];B=next(t for t in sorted(targets) if t!=A)
 cfg=MaskSmolVLAConfig.from_pretrained(cp);cfg.device='cuda:0'
 torch.manual_seed(42);policy=MaskSmolVLAPolicy.from_pretrained(cp,config=cfg).cuda().eval()
 stats=torch.load(cp/'normalization_stats.pt',weights_only=True,map_location='cpu');pre,_=make_mask_smolvla_pre_post_processors(cfg,stats);mean,std=(stats['action'][k].cuda() for k in ['mean','std'])
 plan=dict(mode='actual_closed_loop_synchronous_simulation',source_episode=ep,checkpoint=str(cp),script_sha256=digest(__file__),target_A=A,target_B=B,cases=a.cases,
  num_steps=cfg.num_steps,chunk_size=cfg.chunk_size,execute_steps=5,control_hz=20,max_steps=400,precision='bf16',noise_seed='100000+observation_step; paired across cases at equal step',
  action_adapter='finite required; pose 6 dimensions clipped [-1,1]; gripper sign(raw); raw and executed saved',
  timing='simulation pauses during inference; video at simulation time 20fps, NOT real-time/dynamic latency evaluation',
  success='Original independent GraspEvaluator: step20 reference, target lift>=0.08m, contact, hold10 frames',
  initial_settling='No scripted settling actions: all actions from step0 produced by policy, as expert settling frames are in training data',
  policy_inputs='wrist RGB+modified aligned mask+9 joint/gripper state+generic instruction; truth only evaluator',
  mask_interventions=dict(dropout50='delete each target pixel with probability 0.5; seed 90000+step',erode5='5x5 ones kernel, 1 erosion iteration, border constant 0',dilate15='15x15 ones kernel, 1 dilation iteration, border constant 0',extra_patch='union with fixed image rectangle rows32:96 cols160:224; synthetic redundant region, not other object GT'))
 (out/'plan.json').write_text(json.dumps(plan,indent=2));results=[]
 for case in a.cases:
  folder=out/case;folder.mkdir();c=dict(meta['config']);c.update(target=B if case=='target_B' else A,output_dir=str(folder),max_steps=400);gc=GraspConfig(**c)
  result=dict(case=case,designated_target=c['target'],success=False,reason='setup_error',steps=0,pose_clipped_elements=0,raw_gripper_outside=0)
  actions=[];raw_actions=[];evals=[];states=[];query_steps=[];chunks=[];masks=[];original_masks=[];frames=0
  try:
   policy.reset()
   with GraspScene(gc) as scene, imageio.get_writer(folder/'rollout.mp4',fps=20,codec='libx264',pixelformat='yuv420p',macro_block_size=1) as writer, (folder/'events.jsonl').open('w') as log:
    obs=scene.reset();controller=scene.sim.validate_openpi_controller();live=scene.sim._env.env.robots[0].part_controllers['right']
    if controller['reference_frame']!='base' or live._goal_update_mode!='achieved':raise ValueError('Controller mismatch')
    initial=scene.sim._env.sim.get_state().flatten().copy();np.save(folder/'initial-state.npy',initial)
    (folder/'model.xml').write_text(scene.sim._env.env.model.get_xml())
    result['initial_state_sha256']=__import__('hashlib').sha256(initial.tobytes()).hexdigest()
    result['source_initial_rgb_equal']=bool(np.array_equal(obs.wrist.rgb,reference_rgb));result['source_joint_max_error']=float(np.max(np.abs(obs.proprioception['joint_pos']-reference_state)))
    evaluator=GraspEvaluator(gc);evaluator.reset(scene.target);queue=[];last_action=np.zeros(7);last_query=-1
    def current_mask(o):
     if not o.wrist.mask_valid:raise ValueError('Unavailable wrist mask')
     if case=='empty':return np.zeros_like(o.wrist.mask)
     if case=='full':return np.ones_like(o.wrist.mask)
     mask=o.wrist.mask.copy()
     if case=='dropout50':return (mask*(np.random.default_rng(90000+o.step_index).random(mask.shape)>=.5)).astype(np.uint8)
     if case=='erode5':return cv2.erode(mask,np.ones((5,5),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
     if case=='dilate15':return cv2.dilate(mask,np.ones((15,15),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
     if case=='extra_patch':mask[32:96,160:224]=1
     return mask
    def record(o,e):
     nonlocal frames
     mask=current_mask(o);masks.append(mask);original_masks.append(o.wrist.mask.copy());states.append(np.concatenate([o.proprioception['joint_pos'],o.proprioception['gripper_qpos']]));evals.append(e)
     canvas=Image.new('RGB',(1024,640),(20,24,30));d=ImageDraw.Draw(canvas)
     external=Image.fromarray(o.rgb).resize((512,512));rgb=o.wrist.rgb;overlay=rgb.copy();sel=mask.astype(bool);overlay[sel]=(.6*rgb[sel]+.4*np.array([255,120,20])).astype(np.uint8)
     canvas.paste(external,(0,100));canvas.paste(Image.fromarray(overlay).resize((512,512)),(512,100))
     lines=[f'ACTUAL MODEL ROLLOUT | {case} | designated: {c["target"]} | step {o.step_index}/400',
      f'sim {o.step_index/20:.2f}s | lift {e["target_dz"]:.3f}m | contact {e["target_contact"]} | hold {e["hold_count"]}/10 | success {e["custom_success"]}',
      f'last executed: {np.array2string(last_action,precision=3)} | query at {last_query}',
      'External camera: display ONLY                                  Wrist + actual policy mask']
     for y,line in zip([8,30,52,76],lines):d.text((8,y),line,fill='white')
     d.text((8,619),'20Hz simulated control; simulation pauses during inference; no expert actions',fill='white')
     writer.append_data(np.asarray(canvas));frames+=1
     if o.step_index==0:canvas.save(folder/'first-frame.png')
     canvas.save(folder/'last-frame.png')
     log.write(json.dumps(dict(event='observation',step=o.step_index,evaluation=e),default=json_default)+'\n');log.flush()
    with torch.inference_mode():
     for step in range(401):
      evaluation=evaluator.update(obs,read_truth(scene));record(obs,evaluation);result['steps']=obs.step_index
      if evaluation['custom_success']:result.update(success=True,reason='success');break
      if evaluation['wrong_targets']:result['reason']='wrong_target';break
      if obs.step_index>=400:result['reason']='time_limit';break
      if not queue:
       mask=current_mask(obs)
       inputs={CAMERA:torch.from_numpy(obs.wrist.rgb.copy()).permute(2,0,1),'observation.target_mask':torch.from_numpy(mask[None]).float(),
        'observation.target_mask_valid':torch.tensor(True),'observation.state':torch.from_numpy(np.concatenate([obs.proprioception['joint_pos'],obs.proprioception['gripper_qpos']]).astype(np.float32)),'task':obs.instruction}
       noise=torch.randn((1,cfg.chunk_size,cfg.max_action_dim),generator=torch.Generator().manual_seed(100000+obs.step_index)).cuda()
       start=time.perf_counter();batch=pre(default_collate([inputs]))
       with torch.autocast('cuda',dtype=torch.bfloat16):prediction=policy.predict_action_chunk(batch,noise=noise)
       chunk=(prediction.float()[0]*std+mean).cpu().numpy()
       if not np.isfinite(chunk).all():raise ValueError('Nonfinite model action')
       chunks.append(chunk);query_steps.append(obs.step_index);last_query=obs.step_index;queue=list(chunk[:5].copy())
       log.write(json.dumps(dict(event='query',step=obs.step_index,seconds=time.perf_counter()-start))+'\n')
      raw=queue.pop(0);action=np.r_[np.clip(raw[:6],-1,1),np.sign(raw[6])].astype(np.float32)
      result['pose_clipped_elements']+=int((np.abs(raw[:6])>1).sum());result['raw_gripper_outside']+=int(abs(raw[6])>1)
      raw_actions.append(raw);actions.append(action);last_action=action
      log.write(json.dumps(dict(event='action',step=obs.step_index,raw=raw,executed=action),default=json_default)+'\n');log.flush()
      moved=scene.step(action);obs=moved.observation
      if obs.step_index%25==0:print(case,obs.step_index,flush=True)
      # Own explicit horizon/success termination; native done is recorded, not used as target success.
      if moved.done:
       evaluation=evaluator.update(obs,read_truth(scene));record(obs,evaluation);result.update(steps=obs.step_index,success=bool(evaluation['custom_success']),reason='success' if evaluation['custom_success'] else 'environment_done');break
    result['final_evaluation']=evaluation
  except Exception as exc:
   result.update(reason='error',error=f'{type(exc).__name__}: {exc}');(folder/'error.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
  np.savez_compressed(folder/'actions-and-masks.npz',raw_actions=raw_actions,executed_actions=actions,query_steps=query_steps,predicted_chunks=chunks,masks=masks,original_masks=original_masks,states=states)
  result['video_frames']=frames;(folder/'result.json').write_text(json.dumps(result,indent=2,default=json_default));results.append(result);(out/'results.json').write_text(json.dumps(results,indent=2,default=json_default));print(json.dumps(result,default=json_default),flush=True)
 (out/'COMPLETE').write_text('All planned cases attempted; consult results for errors/failures.\n')
if __name__=='__main__':main()
