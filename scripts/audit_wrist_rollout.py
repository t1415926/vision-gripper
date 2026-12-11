"""Read-only replay audit: independent geom masks, training/inference parity and logged outcomes."""
import os,sys,json,hashlib,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'.local/smolvla-deps/lerobot-9f45b7b37cc4b33f8ecdb503aa4d209370bd528d/src'))
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('PYOPENGL_PLATFORM','egl');os.environ.setdefault('MUJOCO_EGL_DEVICE_ID','0');os.environ.setdefault('LIBERO_CONFIG_PATH',str(ROOT/'.local/libero'))
import numpy as np,torch,h5py
from PIL import Image,ImageDraw
from torch.utils.data import default_collate
from vision_arm.training.wrist_data import WristDataset,CAMERA,digest
from vision_arm.data_generation.config import GraspConfig
from vision_arm.data_generation.scene import GraspScene
from vision_arm.data_generation.evaluator import GraspEvaluator
from vision_arm.data_generation.experts.base import read_truth
from vision_arm.smolvla.configuration_mask_smolvla import MaskSmolVLAConfig
from vision_arm.smolvla.modeling_mask_smolvla import MaskSmolVLAPolicy
from vision_arm.smolvla.processor_mask_smolvla import make_mask_smolvla_pre_post_processors
from lerobot.processor.factory import load_pretrained_policy_processors

run=ROOT/'outputs/mask-experiments/wrist-v1-closed-loop-v1';out=ROOT/'reports/wrist-input-audit';out.mkdir(exist_ok=False)
plan=json.loads((run/'plan.json').read_text());cp=Path(plan['checkpoint']);manifest=json.loads((cp.parent.parent/'manifest.json').read_text())
with h5py.File(plan['source_episode']['path']) as f:meta=json.loads(f.attrs['metadata_json']);source_rgb=f['observations/wrist_rgb'][0];source_mask=f['observations/wrist_mask'][0]
cfg=MaskSmolVLAConfig.from_pretrained(cp);cfg.device='cuda:0';policy=MaskSmolVLAPolicy.from_pretrained(cp,config=cfg).cuda().eval()
stats=torch.load(cp/'normalization_stats.pt',map_location='cpu',weights_only=True);pre,post=make_mask_smolvla_pre_post_processors(cfg,stats);saved_pre,saved_post=load_pretrained_policy_processors(cp)
mean,std=(stats['action'][k].cuda() for k in ['mean','std'])
report={'cases':{},'files':{str(p.relative_to(ROOT)):digest(p) for p in [ROOT/'scripts/rollout_wrist_smolvla.py',ROOT/'vision_arm/smolvla/spatial_mask.py',ROOT/'vision_arm/smolvla/modeling_mask_smolvla.py',cp/'model.safetensors']}}
report['stats_equal_manifest']={key:{k:bool(torch.equal(stats[key][k],torch.tensor(manifest['normalization'][key][k],dtype=torch.float32))) for k in ['mean','std']} for key in stats}
def compare(x,y):
 return {k:(dict(equal=bool(torch.equal(x[k],y[k])),shape=list(x[k].shape),dtype=str(x[k].dtype),max_abs=float((x[k].float()-y[k].float()).abs().max())) if torch.is_tensor(x[k]) else dict(equal=x[k]==y[k])) for k in x if k in y}
def inp(o):
 return {CAMERA:torch.from_numpy(o.wrist.rgb.copy()).permute(2,0,1),'observation.target_mask':torch.from_numpy(o.wrist.mask[None].copy()).float(),'observation.target_mask_valid':torch.tensor(o.wrist.mask_valid),'observation.state':torch.from_numpy(np.concatenate([o.proprioception['joint_pos'],o.proprioception['gripper_qpos']]).astype(np.float32)),'task':o.instruction}
ds=WristDataset(manifest,'val',cfg.chunk_size);idx=next(i for i,e in enumerate(ds.episodes) if e['path']==plan['source_episode']['path']);offset=ds.ends[idx-1] if idx else 0;training_raw=ds[offset];ds.close()
for case in ['target_A','target_B']:
 z=np.load(run/case/'actions-and-masks.npz');old=json.loads((run/case/'result.json').read_text());c=meta['config'].copy();c.update(target=old['designated_target'],output_dir=str(out/case),max_steps=400);gc=GraspConfig(**c)
 rec={'target':gc.target,'mask_mismatches':[],'state_max_error':0.,'raw_geom_checks':[],'query_recomputations':[]};rows=[]
 with GraspScene(gc) as scene:
  obs=scene.reset();env=scene.sim._env.env;evaluator=GraspEvaluator(gc);evaluator.reset(scene.target)
  rec['identity']=dict(name=scene.target.name,root_body=scene.target.root_body,body_id=scene.target.body_id,instance_pixel_ids=scene.target.instance_pixel_ids,visual_geom_names=scene.target.visual_geom_names)
  rec['initial_rgb_equal_source']=bool(np.array_equal(obs.wrist.rgb,source_rgb));rec['initial_mask_equal_source']=bool(np.array_equal(obs.wrist.mask,source_mask))
  # Identify body geometry independently of instances_to_ids and TargetResolver.
  body=env.sim.model.body_name2id(env.objects_dict[gc.target].root_body)
  descendants=[]
  for b in range(env.sim.model.nbody):
   ancestor=b
   while ancestor>0 and ancestor!=body:ancestor=int(env.sim.model.body_parentid[ancestor])
   if ancestor==body:descendants.append(b)
  geoms=np.where(np.isin(env.sim.model.geom_bodyid,descendants))[0]
  manual_z={};manual_hold={};gripper=env.robots[0].gripper['right'];query_map={int(t):i for i,t in enumerate(z['query_steps'])}
  for step in range(len(z['executed_actions'])+1):
   ev=evaluator.update(obs,read_truth(scene));state=np.concatenate([obs.proprioception['joint_pos'],obs.proprioception['gripper_qpos']]);rec['state_max_error']=max(rec['state_max_error'],float(np.abs(state-z['states'][step]).max()))
   if not np.array_equal(obs.wrist.mask,z['masks'][step]):rec['mask_mismatches'].append(step)
   if step==20:
    manual_z={name:float(env.sim.data.body_xpos[env.sim.model.body_name2id(obj.root_body),2]) for name,obj in env.objects_dict.items()}
   independent={}
   for name,obj in env.objects_dict.items():
    dz=0 if not manual_z else float(env.sim.data.body_xpos[env.sim.model.body_name2id(obj.root_body),2]-manual_z[name]);contact=bool(env._check_grasp(gripper,obj.contact_geoms));manual_hold[name]=manual_hold.get(name,0)+1 if manual_z and dz>=.08 and contact else 0
    independent[name]=dict(dz=dz,contact=contact,hold=manual_hold[name])
   if step in [0,20,40,len(z['executed_actions'])]:
    seg=env.sim.render(camera_name='robot0_eye_in_hand',width=256,height=256,depth=False,segmentation=True)
    independent_mask=np.isin(seg[::-1,:,1],geoms).astype(np.uint8)
    rec['raw_geom_checks'].append(dict(step=step,equal=bool(np.array_equal(independent_mask,obs.wrist.mask)),pixels=int(independent_mask.sum()),body_id=body,geom_ids=geoms.tolist()))
    pic=obs.wrist.rgb.copy();sel=obs.wrist.mask.astype(bool);pic[sel]=(.5*pic[sel]+.5*np.array([255,100,0])).astype(np.uint8)
    canvas=Image.new('RGB',(768,294),(25,25,25));canvas.paste(Image.fromarray(obs.rgb),(0,38));canvas.paste(Image.fromarray(obs.wrist.rgb),(256,38));canvas.paste(Image.fromarray(pic),(512,38));d=ImageDraw.Draw(canvas);d.text((5,4),f'{case} target={gc.target} step={step} | external / wrist / input mask',fill='white');canvas.save(out/f'{case}-step{step:03}.png')
   if step in [0,20,40]:
    raw=inp(obs);b=pre(default_collate([raw]));bs=saved_pre(default_collate([raw]));rec.setdefault('processor_comparison',{})[str(step)]=compare(b,bs)
    if case=='target_A' and step==0:
     tr={k:v for k,v in training_raw.items() if k not in ['action','action_is_pad']};rec['training_vs_rollout_raw']=compare(default_collate([tr]),default_collate([raw]));rec['training_vs_rollout_processed']=compare(pre(default_collate([tr])),b)
    with torch.inference_mode():
     images,_=policy.prepare_images(b);image,mask=images[0];rec.setdefault('prepared_ranges',{})[str(step)]=dict(image_min=float(image.min()),image_max=float(image.max()),mask_min=float(mask.min()),mask_max=float(mask.max()),image_shape=list(image.shape),mask_shape=list(mask.shape))
     noise=torch.randn((1,cfg.chunk_size,cfg.max_action_dim),generator=torch.Generator().manual_seed(100000+step)).cuda();policy.reset()
     with torch.autocast('cuda',dtype=torch.bfloat16):pred=policy.predict_action_chunk(b,noise=noise)
     actual=(pred.float()[0]*std+mean).cpu().numpy();via_post=saved_post(pred.float())[0].cpu().numpy()
     rec['query_recomputations'].append(dict(step=step,max_error_saved=float(np.abs(actual-z['predicted_chunks'][query_map[step]]).max()),manual_vs_saved_post_max_error=float(np.abs(actual-via_post).max())))
   if step==len(z['executed_actions']):
    rec['final_evaluation_replay']=ev;rec['independent_object_lift_contact']=independent;rec['matches_recorded_final']=ev==old['final_evaluation'];break
   obs=scene.step(z['executed_actions'][step]).observation
  rec['controller']=scene.sim.validate_openpi_controller();rec['controller_update_mode']=env.robots[0].part_controllers['right']._goal_update_mode
 report['cases'][case]=rec;(out/'audit.json').write_text(json.dumps(report,indent=2));print(case,json.dumps(rec),flush=True)
# Connector spatial cell mapping test against real connector with synthetic patch coordinates.
connector=policy.model.vlm_with_expert.get_vlm_model().connector
scale=policy.model.vlm_with_expert.config.scale_factor;side=512//policy.model.vlm_with_expert.config.vision_config.patch_size
coords=torch.arange(side*side).float().reshape(1,side*side,1);shuffled=connector.pixel_shuffle(coords,scale).sort(-1).values
expected=torch.tensor([[sorted((r*scale+dr)*side+c*scale+dc for dr in range(scale) for dc in range(scale)) for r in range(side//scale) for c in range(side//scale)]],dtype=torch.float32)
report['connector_cell_mapping']=dict(patch_grid=side,scale=scale,row_major_equal=bool(torch.equal(shuffled,expected)))
(out/'audit.json').write_text(json.dumps(report,indent=2));print('AUDIT COMPLETE',flush=True)
