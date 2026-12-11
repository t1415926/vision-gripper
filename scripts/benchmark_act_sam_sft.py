"""Bounded real-data SFT resource probe; never resumes a trained optimizer."""
import argparse, json, os, time
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import default_collate
from contextlib import nullcontext
from vision_arm.act_sam.training import build_act_policy
from vision_arm.vision_mask_flow.processor import make_vision_mask_flow_pre_post_processors
from vision_arm.training.wrist_data import WristDataset
from vision_arm.training.wrist_trainer import seed_all

p = argparse.ArgumentParser()
p.add_argument('--grid', type=int, required=True)
p.add_argument('--batch', type=int, required=True)
p.add_argument('--accum', type=int, default=1)
p.add_argument('--rounds', type=int, default=4)
p.add_argument('--output', required=True)
a=p.parse_args()
if a.grid!=8 or a.batch<1 or a.rounds<1 or a.accum<1:raise ValueError('ACT A requires grid8 and positive probe counts')
rank=int(os.environ.get('RANK',0)); world=int(os.environ.get('WORLD_SIZE',1)); local=int(os.environ.get('LOCAL_RANK',0))
torch.set_num_threads(2); torch.cuda.set_device(local);device=torch.device('cuda',local)
if world>1: dist.init_process_group('nccl')
seed_all(42)
root=Path(__file__).resolve().parents[1]
base=json.loads((root/'configs/sft/act-sam-r50-grid8-resnet50.json').read_text())['args']
manifest=json.loads(Path(base['manifest']).read_text())
from types import SimpleNamespace
base.update(output=a.output,resume=None,vision_grid_size=8)
Path(a.output).mkdir(parents=True,exist_ok=False) if rank==0 else None
if world>1:dist.barrier()
policy,_,_,_=build_act_policy(SimpleNamespace(**base),manifest,device)
stats={k:{f:torch.tensor(v[f],dtype=torch.float32) for f in ('mean','std')} for k,v in manifest['normalization'].items()}
pre,_=make_vision_mask_flow_pre_post_processors(policy.config,stats)
data=WristDataset(manifest,'train',50,2)
batch=pre(default_collate([data[rank*a.batch+i] for i in range(a.batch)]))
batch={k:v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()}
model=DistributedDataParallel(policy,device_ids=[local],find_unused_parameters=False) if world>1 else policy
opt=torch.optim.AdamW(policy.get_optim_params(),lr=1e-4,weight_decay=1e-10)
shapes={}
def hook(name):
 def fn(m,i,o): shapes[name]=list(o.shape) if torch.is_tensor(o) else str(type(o))
 return fn
handles=[policy.model.resnet_encoder.backbone.layer3.register_forward_hook(hook('layer3')),policy.model.mask_fusion.mask_downscaling[0].register_forward_hook(hook('mask_conv1')),policy.model.mask_fusion.mask_downscaling[3].register_forward_hook(hook('mask_conv2'))]
policy.train(); torch.cuda.reset_peak_memory_stats(); times=[];losses=[]
for step in range(a.rounds+1):
 torch.cuda.synchronize();start=time.perf_counter();opt.zero_grad(set_to_none=True)
 for micro in range(a.accum):
  sync=model.no_sync() if world>1 and micro<a.accum-1 else nullcontext()
  with sync,torch.autocast('cuda',dtype=torch.bfloat16):
   loss,_=model(batch);scaled=loss/a.accum
  if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
  scaled.backward()
 grads=[p.grad for p in policy.parameters() if p.requires_grad]
 if not grads or any(g is None or not torch.isfinite(g).all() for g in grads): raise RuntimeError('Missing or nonfinite gradient')
 norm=torch.nn.utils.clip_grad_norm_(policy.parameters(),10.);opt.step();torch.cuda.synchronize()
 elapsed=time.perf_counter()-start
 if world>1:
  t=torch.tensor(elapsed,device=device);dist.all_reduce(t,op=dist.ReduceOp.MAX);elapsed=t.item()
 if step:times.append(elapsed);losses.append(loss.item())
peak=torch.cuda.max_memory_allocated()/1024**3;reserved=torch.cuda.max_memory_reserved()/1024**3
report=dict(grid=a.grid,world=world,rank=rank,microbatch=a.batch,accum=a.accum,global_batch=a.batch*a.accum*world,step_seconds=times,samples_per_second=a.batch*a.accum*world/(sum(times)/len(times)),peak_allocated_gib=peak,peak_reserved_gib=reserved,losses=losses,grad_norm=float(norm),shapes=shapes,initialization=policy.config.provenance['vision_initialization'],note='Repeated real batch, one warmup step; shared GPU load; excludes IO, validation, checkpoints; optimizer probe uses common lr.')
out=Path(a.output);out.mkdir(parents=True,exist_ok=True);(out/f'rank-{rank}.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('initialization',)}),flush=True)
data.close()
if world>1:dist.destroy_process_group()
