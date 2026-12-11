"""Reproduce the spatial-v2 SFT baseline with a 8x8 ACT CVAE head.

Defaults to a bounded 10-step smoke. Full SFT requires --full explicitly.
"""
import argparse, datetime, hashlib, json, os, subprocess, tarfile
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',required=True)
p.add_argument('--config',default='configs/sft/act-sam-r50-grid8-resnet50.json')
p.add_argument('--dry-run',action='store_true',help='Print full resolved arguments without starting training')
p.add_argument('--full',action='store_true',help='Start 50,000 steps; requires user authorization')
a=p.parse_args();root=Path(__file__).resolve().parents[1];os.chdir(root)
out=Path(a.output).resolve()
if out.exists():raise FileExistsError(out)
if not any(x in out.name for x in ('act-sam-r50-grid8','act-sam-r18-grid8','act-sam-r50-native','act-sam-r18-native')):raise ValueError('Output name must contain act-sam-r50-grid8')
settings=json.loads((root/a.config).read_text())
if settings['act'] != dict(hidden=512,heads=8,ffn=3200,decoder_layers=7,posterior_layers=4,latent=32,kl_weight=10,dropout=.1,temporal_aggregation=False,initialization='Xavier uniform matrices / PyTorch default vectors and biases',reference='742c753c0d4a5d87076c8f69e5628c79a8cc5488'):
 raise ValueError('ACT settings differ from the implemented pinned defaults')
base_path=root/settings['baseline_run']
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
if sha(base_path)!=settings['baseline_run_sha256']:
 raise ValueError('Baseline run metadata changed')
base=json.loads(base_path.read_text());args=dict(settings['args'])
if sha(args['manifest'])!=settings['manifest_sha256']:
 raise ValueError('Baseline data manifest changed')
if sha(settings['imagenet_weights']['path'])!=settings['imagenet_weights']['sha256']:
 raise ValueError('ImageNet initialization changed')
args.update(output=str(out),policy_type='act_sam',resume=None,extend_training=False)
if not a.full:args.update(stop_after=10,log_every=1,eval_every=10,save_every=10,val_max_samples=64,action_eval_samples=4)
# Every full run starts from original teacher + ImageNet initialization, never smoke/SFT optimizer.
command=['bash','scripts/launch_wrist_training.sh']
for key,value in args.items():
 if key=='schedule_steps' or value is None:continue
 flag='--'+key.replace('_','-')
 if isinstance(value,bool):
  if key in ('resnet_pretrained','resnet_freeze'):command.append(flag if value else '--no-'+key.replace('_','-'))
  elif value:command.append(flag)
 elif isinstance(value,(list,tuple)):command.extend([flag,*map(str,value)])
 else:command.extend([flag,str(value)])
if a.dry_run:
 print(__import__('shlex').join(['env','NPROC=4','CUDA_VISIBLE_DEVICES=0,1,2,3','OMP_NUM_THREADS=2']+command));raise SystemExit(0)
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d-%H%M%S')
report=root/'reports'/('act-sam-r50-grid8-launch-'+stamp+'-'+str(os.getpid()));report.mkdir(parents=True)
files=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z']).decode().split('\0');files=sorted({x for x in files if x and Path(x).is_file()})
# Include Python source packages accidentally excluded by broad Git ignore rules.
files=sorted(set(files) | {str(p) for p in Path("vision_arm").rglob("*.py")})
with tarfile.open(report/'code.tar.gz','w:gz') as tar:
 for f in files:tar.add(f,arcname=f,recursive=False)
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
(report/'files-sha256.json').write_text(json.dumps({f:sha(f) for f in files},indent=2)+'\n')
(report/'working-tree.diff').write_bytes(subprocess.check_output(['git','diff','HEAD','--binary']))
(report/'git-status.txt').write_bytes(subprocess.check_output(['git','status','--porcelain=v1','-uall']))
(report/'packages.txt').write_bytes(subprocess.check_output(['/home/Dts/.conda/envs/Dts/bin/python','-m','pip','freeze']))
metadata=dict(command=command,args=args,baseline_run=str(base_path),baseline_sha256=sha(base_path),manifest_sha256=sha(args['manifest']),git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),world_size=4,global_batch=32,seed=42,initialization=('official_joint: original SAM-dense teacher Mask + ImageNet backbone specified in config, fresh visual projection and direct state9 projection, official joint transformer and ACT CVAE; fresh optimizer/step0' if args.get('act_fusion_type')=='official_joint' else 'original SAM-dense teacher Mask/state + cached torchvision IMAGENET1K_V2, original fresh condition encoder; fresh ACT; fresh optimizer and step=0'),differences={k:dict(baseline=base['args'].get(k),act=v) for k,v in args.items() if v!=base['args'].get(k)},output=str(out))
(report/'launch.json').write_text(json.dumps(metadata,indent=2)+'\n')
print('Reproducibility record:',report,flush=True);print('Command:',__import__('shlex').join(command),flush=True)
env=dict(os.environ,NPROC='4',CUDA_VISIBLE_DEVICES='0,1,2,3',OMP_NUM_THREADS='2')
process=subprocess.Popen(command,env=env)
import time,shutil
for _ in range(600):
 if out.exists() or process.poll() is not None:break
 time.sleep(.1)
if out.exists():
 (out/'reproducibility.json').write_text(json.dumps(dict(report=str(report),**metadata),indent=2)+'\n')
 shutil.copy2(report/'code.tar.gz',out/'code-act-sam-r50-grid8.tar.gz')
 shutil.copy2(report/'files-sha256.json',out/'code-files-sha256.json')
 shutil.copy2(root/a.config,out/'experiment-settings.json')
returncode=process.wait()
(report/'exit-code.txt').write_text(str(returncode)+'\n')
if out.exists():
 (out/'reproducibility.json').write_text(json.dumps(dict(report=str(report),**metadata),indent=2)+'\n')
 # Keep the actual dependency snapshot next to checkpoints, not only a clean Git commit.
 import shutil
 shutil.copy2(report/'code.tar.gz',out/'code-act-sam-r50-grid8.tar.gz');shutil.copy2(report/'files-sha256.json',out/'code-files-sha256.json')
raise SystemExit(returncode)
