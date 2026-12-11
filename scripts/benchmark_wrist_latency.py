"""CUDA batch-1 latency and paired offline quality; no simulator actions executed."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
src = ROOT / '.local/smolvla-deps/lerobot-9f45b7b37cc4b33f8ecdb503aa4d209370bd528d/src'
if src.is_dir():
    sys.path.insert(0, str(src))
import numpy as np
import torch
from torch.utils.data import default_collate
from vision_arm.training.wrist_data import WristDataset, digest


def distribution(values):
    x = np.asarray(values, dtype=float)
    return dict(n=len(x), mean_ms=float(x.mean()), p50_ms=float(np.percentile(x,50)),
                p95_ms=float(np.percentile(x,95)), p99_ms=float(np.percentile(x,99)),
                min_ms=float(x.min()), max_ms=float(x.max()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--steps',type=int,nargs='+',default=[10,5,2,1])
    p.add_argument('--samples',type=int,default=64);p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--warmup',type=int,default=20);p.add_argument('--seed',type=int,default=123)
    p.add_argument('--precision',choices=['bf16','fp32'],default='bf16')
    a=p.parse_args()
    if min(a.samples,a.rounds,a.warmup,*a.steps)<1 or len(set(a.steps))!=len(a.steps):
        p.error('Positive unique step counts and positive sample/round/warmup counts required')
    if not torch.cuda.is_available():raise RuntimeError('CUDA benchmark requires a GPU')
    cp=Path(a.checkpoint).resolve();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    if not (cp/'COMPLETE').is_file():raise ValueError('Incomplete checkpoint')
    manifest_path=cp.parent.parent/'manifest.json';manifest=json.loads(manifest_path.read_text())
    from vision_arm.smolvla.configuration_mask_smolvla import MaskSmolVLAConfig
    from vision_arm.smolvla.modeling_mask_smolvla import MaskSmolVLAPolicy
    from vision_arm.smolvla.processor_mask_smolvla import make_mask_smolvla_pre_post_processors
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','4')))
    torch.manual_seed(a.seed)
    cfg=MaskSmolVLAConfig.from_pretrained(cp);original_steps=cfg.num_steps;cfg.device='cuda:0'
    ds=WristDataset(manifest,'val',cfg.chunk_size)
    ids=torch.randperm(len(ds),generator=torch.Generator().manual_seed(a.seed))[:a.samples].tolist()
    # Disk read, decode and dataset validation excluded from inference latency.
    raws=[ds[i] for i in ids];ds.close()
    inputs=[{k:v for k,v in r.items() if k not in ('action','action_is_pad')} for r in raws]
    policy=MaskSmolVLAPolicy.from_pretrained(cp,config=cfg).cuda().eval()
    stats=torch.load(cp/'normalization_stats.pt',weights_only=True,map_location='cpu')
    pre,_=make_mask_smolvla_pre_post_processors(cfg,stats)
    mean,std=(stats['action'][k].cuda() for k in ('mean','std'))
    def amp():return torch.autocast('cuda',dtype=torch.bfloat16) if a.precision=='bf16' else nullcontext()
    def decide(raw, noise=None):
        batch=pre(default_collate([raw]))
        with amp():pred=policy.predict_action_chunk(batch,noise=noise)
        return (pred.float()[0]*std+mean).cpu().numpy()
    def smi():
        return subprocess.run(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,utilization.gpu,temperature.gpu,clocks.sm,power.draw','--format=csv'],capture_output=True,text=True).stdout
    meta=dict(args=vars(a),checkpoint=str(cp),manifest_sha256=digest(manifest_path),
        original_num_steps=original_steps,chunk_size=cfg.chunk_size,n_action_steps=cfg.n_action_steps,
        device=torch.cuda.get_device_name(0),python=platform.python_version(),torch=torch.__version__,
        cuda=torch.version.cuda,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        cpu_threads=torch.get_num_threads(),gpu_before=smi(),sample_indices=ids,
        boundaries='In-memory uint8 CHW RGB/mask/state + instruction -> collate/tokenize/normalize/H2D -> model -> denormalize/D2H numpy. Excludes disk, camera, mask generation, network, simulator, rendering, model loading.',
        timing='perf_counter with CUDA synchronize at outer endpoints; diagnostic component timings use extra stage barriers; no torch.compile; no action clipping; repeated warmup per setting and round.')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    timings={n:[] for n in a.steps};quality={};components={}
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), (out/'timings.jsonl').open('w') as stream:
        # Balanced randomized order limits monotonic warmup/thermal bias.
        for rnd in range(a.rounds):
            order=a.steps.copy();random.Random(a.seed+rnd).shuffle(order)
            for n in order:
                policy.config.num_steps=policy.model.config.num_steps=n
                for i in range(a.warmup):decide(inputs[i%len(inputs)])
                for i,raw in enumerate(inputs):
                    torch.cuda.synchronize();start=time.perf_counter()
                    result=decide(raw)
                    torch.cuda.synchronize();ms=(time.perf_counter()-start)*1000
                    if not np.isfinite(result).all():raise ValueError('Nonfinite action')
                    row=dict(round=rnd,num_steps=n,sample_index=ids[i],decision_ms=ms)
                    timings[n].append(ms);stream.write(json.dumps(row)+'\n')
                stream.flush();print(json.dumps(dict(round=rnd,num_steps=n,latency=distribution(timings[n]))),flush=True)
        # Paired quality: same frames AND same initial flow noise for all settings.
        noises=[torch.randn((1,cfg.chunk_size,cfg.max_action_dim),generator=torch.Generator().manual_seed(a.seed+10000+i)).cuda() for i in range(len(inputs))]
        predictions={}
        for n in a.steps:
            policy.config.num_steps=policy.model.config.num_steps=n
            preds=[];stage=[]
            for i,raw in enumerate(inputs):
                torch.cuda.synchronize();t0=time.perf_counter()
                batch=pre(default_collate([raw]));torch.cuda.synchronize();t1=time.perf_counter()
                with amp():pred=policy.predict_action_chunk(batch,noise=noises[i])
                torch.cuda.synchronize();t2=time.perf_counter()
                result=(pred.float()[0]*std+mean).cpu().numpy();torch.cuda.synchronize();t3=time.perf_counter()
                preds.append(result);stage.append([(t1-t0)*1000,(t2-t1)*1000,(t3-t2)*1000])
            pred=np.array(preds);predictions[str(n)]=pred
            target=np.array([r['action'].numpy() for r in raws]);valid=np.array([~r['action_is_pad'].numpy() for r in raws])
            err=pred-target
            if not np.isfinite(pred).all():raise ValueError('Nonfinite paired prediction')
            quality[n]=dict(valid_chunk_mse=float((err**2)[valid].mean()),
                first_action_mse=float((err[:,0]**2).mean()),first5_mse=float((err[:,:5]**2)[valid[:,:5]].mean()),
                per_dim_mae=np.abs(err)[valid].mean(0).tolist(),
                out_of_range_fraction=float((np.abs(pred)[valid]>1).mean()))
            components[n]={name:distribution(np.array(stage)[:,j]) for j,name in enumerate(['preprocess','model','postprocess'])}
        np.savez_compressed(out/'paired_predictions.npz',sample_indices=ids,target=target,valid=valid,**predictions)
    summary={str(n):dict(decision=distribution(timings[n]),components=components[n],quality=quality[n],
        sustained_calls_per_second=1000/np.mean(timings[n]),
        deadline_miss_fraction={str(hz):float((np.array(timings[n])>1000/hz).mean()) for hz in [4,10,20]},
        serial_update_hz={str(k):1/(np.mean(timings[n])/1000+k/20) for k in [1,2,5]}) for n in a.steps}
    meta.update(gpu_after=smi(),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
