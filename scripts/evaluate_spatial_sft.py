"""Evaluate a standalone SFT Flow policy with the pinned single-closure physics contract.

Uses the same eval_cases entry point as the original 140/200 expert. No optimizer,
residual policy or RL checkpoint is constructed. Full evaluation is intentionally
separate from the SFT smoke launcher.
"""
import argparse, hashlib, json, os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'.local/smolvla-deps/lerobot-9f45b7b37cc4b33f8ecdb503aa4d209370bd528d/src'))

def read(path):return json.loads(Path(path).read_text())
def save(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--checkpoint',required=True)
 p.add_argument('--output',required=True)
 p.add_argument('--suite',choices=['fixed','fresh'],required=True)
 p.add_argument('--baseline',help='Root with config.json, cases.json and rows.json')
 p.add_argument('--gpu',type=int,default=0)
 args=p.parse_args();os.chdir(ROOT)
 out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
 os.environ['MUJOCO_EGL_DEVICE_ID']=str(args.gpu);os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
 from scripts.posttrain_spatial_ppo import seed_all,provenance,eval_cases
 from vision_arm.rl.ppo import ExpertFeatures
 cfg=read('outputs/expert-locked-fixed200-20261127-122143/config.json')
 cfg.update(checkpoint=str(Path(args.checkpoint).resolve()),device=f'cuda:{args.gpu}',egl_gpu=args.gpu,run_kind='SFT_evaluation_only')
 case_path=Path('outputs/sft-spatial16-evaluation-cases-20261127-124945/cases.json')
 case_provenance=read(case_path.with_name('provenance.json'))
 if hashlib.sha256(case_path.read_bytes()).hexdigest()!=case_provenance['case_sha256']:
  raise ValueError('Frozen evaluation cases changed')
 pools=read(case_path);cases=pools[args.suite]
 if args.suite=='fixed':assert cases==read('outputs/expert-locked-fixed200-20261127-122143/cases.json')
 manifest=read('outputs/spatial-v2-r50-training-20261120/training-manifest-teacher-normalized.json')
 train={e['scene'] for e in manifest['episodes'] if e['split']=='train'}
 assert len(cases)==200 and len({c['id'] for c in cases})==200
 assert not any(c['group'] in train for c in cases)
 assert len({c['family'] for c in cases})==4
 baseline=None
 if args.baseline:
  b=Path(args.baseline);bcfg=read(b/'config.json');assert read(b/'cases.json')==cases
  for k in ('single_grasp','noise_seed','num_steps','execute_steps'):
   if bcfg[k]!=cfg[k]:raise ValueError('Evaluation contract differs: '+k)
  baseline={r['id']:r for r in read(b/'rows.json')}
  assert set(baseline)=={c['id'] for c in cases}
 save(out/'cases.json',cases);provenance(out,cfg);seed_all(cfg['seed'])
 expert=ExpertFeatures(cfg['checkpoint'],cfg['device'],cfg['num_steps'],cfg['noise_seed'])
 try:report=eval_cases(out/'evaluation',cases,cfg,expert,None)
 finally:expert.close()
 rows=read(out/'evaluation/rows.json');save(out/'rows.json',rows)
 report.update(suite=args.suite,checkpoint=cfg['checkpoint'],training_performed=False)
 if baseline is not None:
  paired={}
  for family in ('all','tilted','side','geometry','intercept'):
   selected=[r for r in rows if family=='all' or r['family']==family]
   valid=all(not r.get('error') and not baseline[r['id']].get('error') and r['physical_audit'] and baseline[r['id']]['physical_audit'] for r in selected)
   paired[family]=dict(valid=valid,improved=[r['id'] for r in selected if not baseline[r['id']]['success'] and r['success']],regressed=[r['id'] for r in selected if baseline[r['id']]['success'] and not r['success']])
   paired[family].update(improved_count=len(paired[family]['improved']),regressed_count=len(paired[family]['regressed']))
  report['paired']=paired
 save(out/'result.json',report)
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
