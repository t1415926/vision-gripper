"""Small explicit evaluation plan; diagnostic JSONL/video, not a dataset collector."""
import argparse,json,hashlib,traceback,shutil
from pathlib import Path
from dataclasses import replace,asdict
import numpy as np
import imageio.v2 as imageio
import cv2
from vision_arm.data_generation.config import load_config
from vision_arm.data_generation.scene import GraspScene
from vision_arm.data_generation.experts.base import read_truth
from vision_arm.data_generation.experts.grasp_fsm import GraspFSM,ExpertFailure
from vision_arm.data_generation.evaluator import GraspEvaluator
from vision_arm.data_generation.target_mask import TargetMappingError

def js(v):
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,np.generic):return v.item()
 raise TypeError(type(v).__name__)
def write(p,v):p.write_text(json.dumps(v,default=js,indent=2,allow_nan=False))
def video_frame(o,label):
 rgb=o.rgb.copy();rgb[o.mask.astype(bool)]=(rgb[o.mask.astype(bool)]*.55+np.array([40,220,40])*.45).astype('uint8')
 rgb=cv2.copyMakeBorder(rgb,32,0,0,0,cv2.BORDER_CONSTANT)
 cv2.putText(rgb,label,(5,20),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1)
 return rgb

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--mode',choices=['debug','fixed','switch','final','negative'],default='debug');p.add_argument('--objects',type=int,default=2);a=p.parse_args()
 out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
 cfg=load_config('configs/data_generation/grasp_cube.yaml')
 if a.mode=='debug':plan=[(0,'cube_1')]
 elif a.mode=='fixed':plan=[(0,'cube_1')]*5
 elif a.mode=='switch':plan=[(0,'cube_1'),(0,'cube_2')]
 elif a.mode=='negative':plan=[(0,'cube_1')]
 else:plan=[(i,target) for i in range(10,20) for target in ('cube_1','cube_2')]
 write(out/'plan.json',{'mode':a.mode,'plan':plan,'objects':a.objects,'retries':0,'expert_version':GraspFSM.version,'initial_state_rule':'seed=1000+index; LIBERO reset sampler; no hidden steps'})
 write(out/'config.json',cfg.to_dict())
 sources={}
 for pattern in ('vision_arm/**/*.py','configs/scenes/*.bddl','configs/data_generation/*.yaml','scripts/*cube*.py'):
  for src in Path('.').glob(pattern):
   dest=out/'source'/src;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
   sources[str(src)]=hashlib.sha256(src.read_bytes()).hexdigest()
 write(out/'source-sha256.json',sources)
 results=[]
 try:
  scene=GraspScene(cfg,object_count=a.objects)
 except Exception:
  write(out/'startup-error.json',{'traceback':traceback.format_exc(),'planned':len(plan),'attempted':0});raise
 with scene:
  for index,(state,target) in enumerate(plan):
   ep=out/f'{index:02d}-state{state}-{target}';ep.mkdir()
   result={'state':state,'target':target,'custom_success':False,'retries':0,'mode':a.mode}
   writer=None
   try:
    scene.config=replace(cfg,initial_state=state,target=target)
    obs=scene.reset();truth=read_truth(scene)
    np.save(ep/'initial-state.npy',scene.sim.initial_state_vector)
    write(ep/'initial.json',{'config':scene.config.to_dict(),'objects':truth.objects,'identity':asdict(scene.target),
      'initial_state_sha256':hashlib.sha256(scene.sim.initial_state_vector.astype('<f8').tobytes()).hexdigest(),
      'model_sha256':hashlib.sha256(scene.sim._env.env.model.get_xml().encode()).hexdigest()})
    expert=GraspFSM(scene.config);expert.reset(scene.target)
    evaluator=GraspEvaluator(scene.config);evaluator.reset(scene.target)
    evaluation=evaluator.update(obs,truth)
    writer=imageio.get_writer(str(ep/'episode.mp4'),fps=20,codec='libx264',pixelformat='yuv420p',macro_block_size=1)
    writer.append_data(video_frame(obs,f'{target} reset'))
    with (ep/'steps.jsonl').open('x') as log:
     log.write(json.dumps({'step':0,'evaluation':evaluation,'truth':truth.objects},default=js)+'\n')
     for _ in range(cfg.max_steps):
      action=expert.act(obs,truth)
      if a.mode=='negative' and expert.stage=='close':
       # Deliberate no-grip ablation: actual actions, no object intervention.
       action[-1]=-1
      stage=expert.stage;phase=int(expert.phase)
      step=scene.step(action);obs=step.observation;truth=read_truth(scene)
      evaluation=evaluator.update(obs,truth)
      env_success=bool(scene.sim._env.check_success())
      log.write(json.dumps({'step':obs.step_index,'time':obs.sim_time,'action':action,'stage':stage,'phase':phase,
       'proprio':dict(obs.proprioception),'truth':truth.objects,'evaluation':evaluation,'mask_valid':obs.mask_valid,
       'mask_pixels':int(obs.mask.sum()),'error':expert.last_error,'environment_success':env_success,
       'environment_success_source':'custom BDDL region predicate (not benchmark)'},default=js,allow_nan=False)+'\n');log.flush()
      writer.append_data(video_frame(obs,f'{target} {stage} {obs.step_index} dz={evaluation["target_dz"]:.3f}'))
      reason=('custom_success' if evaluation['custom_success'] else 'time_limit' if obs.step_index>=cfg.max_steps else
       'env_done' if step.done else 'invalid_mask' if not obs.mask_valid else 'expert_failure' if evaluation['failure_reason'] else None)
      if reason:
       result.update(termination_reason=reason,detail=evaluation['failure_reason']);break
    result.update(evaluation,steps=obs.step_index,environment_success=bool(scene.sim._env.check_success()),environment_success_source='custom BDDL region predicate (not benchmark)')
   except ExpertFailure as ex:
    result.update(termination_reason='time_limit' if str(ex)=='time_limit' else 'invalid_mask' if str(ex)=='invalid_mask' else 'expert_failure',detail=str(ex),steps=obs.step_index,**evaluation)
   except TargetMappingError:
    result.update(termination_reason='target_config_error',detail=traceback.format_exc())
   except Exception:
    result.update(termination_reason='simulation_error',detail=traceback.format_exc())
   finally:
    if writer:writer.close()
   write(ep/'result.json',result);results.append(result);write(out/'results.json',results)
   print(json.dumps(result,default=js),flush=True)
 write(out/'summary.json',{'planned':len(plan),'attempted':len(results),'successes':sum(r['custom_success'] for r in results),'results':results})
if __name__=='__main__':main()
