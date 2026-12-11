"""Bounded predeclared multi-layout acceptance, not batch data generation."""
from pathlib import Path
from dataclasses import replace
import argparse,json,hashlib,traceback
import numpy as np
import imageio.v2 as io
from vision_arm.data_generation.config import load_config
from vision_arm.data_generation.layouts import list_layouts, get_layout
from vision_arm.data_generation.scene import GraspScene
from vision_arm.data_generation.experts.base import read_truth
from vision_arm.data_generation.experts.grasp_fsm import GraspFSM
from vision_arm.data_generation.evaluator import GraspEvaluator
from scripts.inspect_episode import overlay
from scripts.validate_target_masks import audit_frame
p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--scene',action='append');p.add_argument('--state',type=int,action='append');a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
states=a.state or [0,1];layouts=[get_layout(n) for n in a.scene] if a.scene else list_layouts();plan=[(x['scene_id'],i,t) for x in layouts for i in states for t in x['targets']]
(out/'plan.json').write_text(json.dumps({'attempts':plan,'retry_count':0,'states':states,'expert':GraspFSM.version},indent=2))
results=[]
def serial(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 raise TypeError()
for layout in layouts:
 cfg=load_config('configs/data_generation/'+layout['scene_id']+'.yaml')
 with GraspScene(cfg) as scene:
  for index in states:
   reference=None
   for target in layout['targets']:
    name=f'{layout["scene_id"]}-{index}-{target}';ep=out/name;ep.mkdir()
    row={'scene':layout['scene_id'],'initial_state':index,'target':target,'custom_success':False,'retries':0}
    try:
     scene.config=replace(cfg,initial_state=index,target=target);obs=scene.reset();truth=read_truth(scene)
     state=scene.sim.initial_state_vector.copy();np.save(ep/'initial-state.npy',state)
     if reference is not None:np.testing.assert_array_equal(reference,state)
     reference=state.copy();row['state_sha256']=hashlib.sha256(state.astype('<f8').tobytes()).hexdigest()
     audit_frame(scene,obs)
     audit_frame(scene,replace(obs,rgb=obs.wrist.rgb,mask=obs.wrist.mask,mask_status=obs.wrist.mask_status,mask_valid=obs.wrist.mask_valid,camera='robot0_eye_in_hand',wrist=None))
     io.imwrite(ep/'initial.png',np.concatenate([overlay(obs.rgb,obs.mask),overlay(obs.wrist.rgb,obs.wrist.mask)],axis=1))
     expert=GraspFSM(scene.config);expert.reset(scene.target);evaluator=GraspEvaluator(scene.config);evaluator.reset(scene.target)
     evaluation=evaluator.update(obs,truth)
     with io.get_writer(ep/'paired.mp4',fps=20,codec='libx264',pixelformat='yuv420p') as video,(ep/'steps.jsonl').open('x') as log:
      video.append_data(np.concatenate([overlay(obs.rgb,obs.mask),overlay(obs.wrist.rgb,obs.wrist.mask)],axis=1))
      for _ in range(cfg.max_steps):
       action=expert.act(obs,truth).astype(np.float32);phase=expert.stage
       step=scene.step(action);obs=step.observation;truth=read_truth(scene);evaluation=evaluator.update(obs,truth)
       log.write(json.dumps({'step':obs.step_index,'phase':phase,'action':action,'truth':truth.objects,'evaluation':evaluation},default=serial)+'\n')
       video.append_data(np.concatenate([overlay(obs.rgb,obs.mask),overlay(obs.wrist.rgb,obs.wrist.mask)],axis=1))
       if obs.step_index==20:
        if 'spec' in layout:
         for obj in layout['spec']['objects']:
          pos=truth.objects[obj['name']]['position']
          assert np.isfinite(pos).all() and .89 < pos[2] < 1.2
          if obj['asset'] in ('box','cylinder'):assert abs(pos[2]-(.90+obj['size'][-1]))<.003
        else:
         assert all(abs(v['position'][2]-.92)<.003 for v in truth.objects.values())
       if evaluation['custom_success'] or evaluation['failure_reason'] or step.done:break
     row.update(evaluation,steps=obs.step_index)
     io.imwrite(ep/'final.png',np.concatenate([overlay(obs.rgb,obs.mask),overlay(obs.wrist.rgb,obs.wrist.mask)],axis=1))
    except Exception:row['error']=traceback.format_exc()
    results.append(row);(ep/'result.json').write_text(json.dumps(row,indent=2,default=serial));(out/'results.json').write_text(json.dumps(results,indent=2,default=serial))
    print(json.dumps(row,default=serial),flush=True)
print('successes',sum(x['custom_success'] for x in results),'/',len(results))
