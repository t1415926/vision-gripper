"""Paired OFFLINE mask interventions. Expert images are never policy rollouts."""
import argparse,json,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'.local/smolvla-deps/lerobot-9f45b7b37cc4b33f8ecdb503aa4d209370bd528d/src'))
import numpy as np
import torch
import cv2
import h5py
import imageio.v2 as imageio
from PIL import Image,ImageDraw
from torch.utils.data import default_collate
from vision_arm.training.wrist_data import WristDataset,CAMERA,digest

NAMES=['correct','wrong_color_proxy','dropout50','erode5','dilate15','extra_region','empty_valid','full_image']

def interventions(mask,rgb,hue,seed):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);delta=np.abs(hsv[:,:,0].astype(int)-hue);delta=np.minimum(delta,180-delta)
    wrong=((delta<=10)&(hsv[:,:,1]>100)&(hsv[:,:,2]>45)).astype(np.uint8)
    wrong[mask.astype(bool)]=0
    rng=np.random.default_rng(seed)
    return [mask.copy(),wrong,(mask*(rng.random(mask.shape)>=.5)).astype(np.uint8),
        cv2.erode(mask,np.ones((5,5),np.uint8)),cv2.dilate(mask,np.ones((15,15),np.uint8)),
        np.maximum(mask,wrong),np.zeros_like(mask),np.ones_like(mask)]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);p.add_argument('--stride',type=int,default=10);a=p.parse_args()
    if a.stride<1:raise ValueError('stride must be positive')
    cp=Path(a.checkpoint).resolve();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    if not (cp/'COMPLETE').exists():raise ValueError('Incomplete checkpoint')
    mp=cp.parent.parent/'manifest.json';m=json.loads(mp.read_text())
    from vision_arm.smolvla.configuration_mask_smolvla import MaskSmolVLAConfig
    from vision_arm.smolvla.modeling_mask_smolvla import MaskSmolVLAPolicy
    from vision_arm.smolvla.processor_mask_smolvla import make_mask_smolvla_pre_post_processors
    cfg=MaskSmolVLAConfig.from_pretrained(cp);cfg.device='cuda:0'
    ds=WristDataset(m,'val',cfg.chunk_size)
    selected=[]
    for count in [3,5,7]:
        idx=next(i for i,e in enumerate(ds.episodes) if 'color_primitives' in e['scene'] and e['scene'].endswith('_n'+str(count)))
        selected.append(idx)
    plan=dict(mode='offline_fixed_expert_observations_not_rollout',checkpoint=str(cp),manifest_sha256=digest(mp),
        script_sha256=digest(__file__),num_steps=cfg.num_steps,precision='bf16',stride=a.stride,
        selection='First validation episode in manifest for each color_primitives object count 3,5,7; no outcome selection',
        episodes=[ds.episodes[i] for i in selected],conditions=NAMES,
        wrong_mask='HSV color proxy from most frequent saturated non-target hue in first frame; hue fixed through episode, excludes original target pixels. NOT ground truth instance mask; may include multiple regions or become empty.',
        seed_rule='flow noise 70000+group*1000+t; same tensor for all variants at a frame; dropout seed 90000+group*1000+t',
        constants='Same RGB/state/language/checkpoint/noise per comparison. All masks binary and valid=true; no missing-key/valid=false condition. No action clipping. No simulation actions executed.')
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    torch.manual_seed(42);policy=MaskSmolVLAPolicy.from_pretrained(cp,config=cfg).cuda().eval()
    stats=torch.load(cp/'normalization_stats.pt',map_location='cpu',weights_only=True);pre,_=make_mask_smolvla_pre_post_processors(cfg,stats)
    mean,std=(stats['action'][k].cuda() for k in ['mean','std'])
    results=[]
    try:
      with torch.inference_mode():
       for group,idx in enumerate(selected):
        e=ds.episodes[idx];offset=ds.ends[idx-1] if idx else 0;folder=out/f'group-{group+1}';folder.mkdir()
        first=ds[offset];rgb=first[CAMERA].permute(1,2,0).numpy();mask=first['observation.target_mask'][0].numpy().astype(np.uint8)
        hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);eligible=(mask==0)&(hsv[:,:,1]>100)&(hsv[:,:,2]>45)
        if eligible.sum()<20:raise ValueError('No deterministic alternative color candidate')
        hue=int(np.argmax(np.bincount(hsv[:,:,0][eligible],minlength=180)))
        predictions=[];masks=[];rgbs=[];targets=[];pads=[];times=[];sheets=[]
        with imageio.get_writer(folder/'comparison.mp4',fps=20/a.stride,codec='libx264',pixelformat='yuv420p',macro_block_size=1) as writer:
         for t in range(0,e['transitions'],a.stride):
          raw=ds[offset+t];rgb=raw[CAMERA].permute(1,2,0).numpy();mask=raw['observation.target_mask'][0].numpy().astype(np.uint8)
          variants=interventions(mask,rgb,hue,90000+group*1000+t)
          noise=torch.randn((1,cfg.chunk_size,cfg.max_action_dim),generator=torch.Generator().manual_seed(70000+group*1000+t)).cuda()
          preds=[]
          for changed in variants:
           policy.reset();inputs={k:v for k,v in raw.items() if k not in ['action','action_is_pad']};inputs['observation.target_mask']=torch.from_numpy(changed[None]).float()
           batch=pre(default_collate([inputs]))
           with torch.autocast('cuda',dtype=torch.bfloat16):pred=policy.predict_action_chunk(batch,noise=noise.clone())
           pred=(pred.float()[0]*std+mean).cpu().numpy()
           if not np.isfinite(pred).all():raise ValueError('Nonfinite prediction')
           preds.append(pred)
          canvas=Image.new('RGB',(1280,800),(22,25,30));draw=ImageDraw.Draw(canvas)
          draw.text((12,8),'OFFLINE MASK INTERVENTIONS | Expert images replayed; predicted actions NOT executed',fill='white')
          draw.text((12,27),f'Group {group+1} | {e["scene"]} | t={t} ({t/20:.2f}s) | 10 integration steps | paired noise',fill='white')
          for j,(name,changed,pred) in enumerate(zip(NAMES,variants,preds)):
           x=(j%4)*320;y=55+(j//4)*370
           overlay=rgb.copy();on=changed.astype(bool);overlay[on]=(.55*rgb[on]+.45*np.array([255,110,30])).astype(np.uint8)
           canvas.paste(Image.fromarray(overlay),(x+32,y+25));draw.text((x+8,y+4),name,fill='white')
           draw.text((x+8,y+287),f'mask pixels: {changed.sum()} | first action:',fill='white')
           draw.text((x+8,y+306),'xyz '+' '.join(f'{v:+.3f}' for v in pred[0,:3]),fill='white')
           draw.text((x+8,y+325),'rot '+' '.join(f'{v:+.3f}' for v in pred[0,3:6]),fill='white')
           draw.text((x+8,y+344),f'grip {pred[0,6]:+.3f} | delta L2 {np.linalg.norm(pred[0]-preds[0][0]):.3f}',fill='white')
          writer.append_data(np.asarray(canvas));sheets.append(np.asarray(canvas));predictions.append(preds);masks.append(variants);rgbs.append(rgb);targets.append(raw['action'].numpy());pads.append(raw['action_is_pad'].numpy());times.append(t)
          print(f'group={group+1} frame={t} conditions=8',flush=True)
        np.savez_compressed(folder/'raw.npz',steps=times,predictions=predictions,masks=masks,rgb=rgbs,expert_actions=targets,action_is_pad=pads,condition_names=NAMES)
        imageio.imwrite(folder/'first-frame.png',sheets[0]);imageio.imwrite(folder/'last-frame.png',sheets[-1])
        pred=np.array(predictions);diff=pred-pred[:,0:1];valid=~np.array(pads)
        row=dict(group=group+1,episode=e,hue_proxy=hue,queries=len(times),conditions={})
        for j,name in enumerate(NAMES):
         row['conditions'][name]=dict(first_action_delta_l2_mean=float(np.linalg.norm(diff[:,j,0],axis=-1).mean()),
          valid_chunk_delta_mse=float((diff[:,j]**2)[valid].mean()),
          empty_mask_frames=int((np.array(masks)[:,j].sum((1,2))==0).sum()),
          original_target_iou_mean=float(np.mean([np.logical_and(mm[0],mm[j]).sum()/max(1,np.logical_or(mm[0],mm[j]).sum()) for mm in masks])))
        (folder/'observations.json').write_text(json.dumps(row,indent=2));results.append(row)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(4,2,figsize=(14,11),sharex=True)
        for d,name in enumerate(['dx','dy','dz','dRx','dRy','dRz','gripper']):
         ax=axes.flat[d]
         for j,cond in enumerate(NAMES):ax.plot(np.array(times)/20,pred[:,j,0,d],label=cond,linewidth=1)
         ax.set_title(name);ax.grid(alpha=.2)
        axes.flat[7].axis('off');axes.flat[7].legend(*axes.flat[0].get_legend_handles_labels(),loc='center');fig.supxlabel('Expert observation time (s)');fig.suptitle('OFFLINE: first predicted actions, identical observation/noise, changed mask only');fig.tight_layout();fig.savefig(folder/'actions.png',dpi=140);plt.close(fig)
    finally:ds.close()
    (out/'observations.json').write_text(json.dumps(results,indent=2));(out/'COMPLETE').write_text('Offline paired inference finished. No closed-loop outcomes measured.\n')
if __name__=='__main__':main()
