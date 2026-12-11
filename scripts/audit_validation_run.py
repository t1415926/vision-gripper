"""Audit persisted new-platform inputs/actions against the original verified rollout."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from vision_arm.validation.runner import save_json
p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--legacy',required=True);a=p.parse_args()
f=Path(a.run);legacy=Path(a.legacy);z=np.load(legacy/'actions-and-masks.npz');r=json.loads((f/'result.json').read_text())
report={'run_id':f.name,'legacy':str(legacy),'query_comparisons':[],'observation_mismatches':[]}
for path in sorted((f/'queries').glob('*.npz')):
 with np.load(path) as q:
  step=int(q['step']);idx=np.where(z['query_steps']==step)[0]
  if len(idx):report['query_comparisons'].append(dict(step=step,seed=int(q['seed']),max_abs_error=float(np.abs(q['raw_chunk']-z['predicted_chunks'][idx[0]]).max())))
for path in sorted((f/'observations').glob('*.npz')):
 with np.load(path) as o:
  step=int(o['step'])
  if step>=len(z['states']) or not np.array_equal(o['state'],z['states'][step]) or not np.array_equal(o['mask'],z['masks'][step]): report['observation_mismatches'].append(step)
report['final_evaluation_equal']=r['final_evaluation']==json.loads((legacy/'result.json').read_text())['final_evaluation']
report['executed_actions_equal']=np.array_equal(np.stack([np.load(p)['executed'] for p in sorted((f/'actions').glob('*.npz'))]),z['executed_actions'])
report['initial_state_equal']=np.array_equal(np.load(f/'initial-state.npy'),np.load(legacy/'initial-state.npy'))
save_json(f/'legacy-parity.json',report);print(json.dumps(report))
