"""Offline independent audit of diagnostic evidence; never advances simulation."""
import json,hashlib,argparse
from pathlib import Path
import numpy as np
import imageio.v2 as io
p=argparse.ArgumentParser();p.add_argument('root');a=p.parse_args();root=Path(a.root)
rows=[]
for run in ('debug-single-v1','debug-single-v2','fixed-v2','switch-v2','negative-open-v2','final-v2'):
 for ep in sorted((root/run).glob('*-state*-cube_*')):
  initial=json.loads((ep/'initial.json').read_text());result=json.loads((ep/'result.json').read_text());cfg=initial['config']
  logs=[json.loads(s) for s in (ep/'steps.jsonl').read_text().splitlines()]
  assert [r['step'] for r in logs]==list(range(len(logs)))
  stable=logs[cfg['settle_steps']]['truth'];target=cfg['target'];zref=stable[target]['position'][2]
  for n,v in initial['objects'].items():
   pos=np.array(v['position']);post=np.array(stable[n]['position'])
   assert abs(pos[2]-.93)<1e-6 and abs(post[2]-.92)<.002
   assert np.linalg.norm(pos[:2]-post[:2])<.002
  if len(stable)==2:
   assert np.linalg.norm(np.array(stable['cube_1']['position'])[:2]-np.array(stable['cube_2']['position'])[:2])>.15
  hold=0;max_other_dz=0;last_success=False
  for row in logs[1:]:
   action=np.array(row['action']);assert action.shape==(7,) and np.isfinite(action).all() and (abs(action)<=1).all()
   assert row['mask_valid']
   if row['step']<=cfg['settle_steps']:assert np.array_equal(action,[0,0,0,0,0,0,-1])
   truth=row['truth'][target]
   qualified=row['step']>=cfg['settle_steps'] and truth['position'][2]-zref>=cfg['lift_height_m'] and truth['grasped']
   hold=hold+1 if qualified else 0
   assert row['evaluation']['hold_count']==hold
   assert row['evaluation']['custom_success']==(hold>=cfg['hold_steps'])
   assert not last_success
   last_success=hold>=cfg['hold_steps']
   if row['step']>=cfg['settle_steps']:
    for name,v in row['truth'].items():
     if name!=target:max_other_dz=max(max_other_dz,v['position'][2]-stable[name]['position'][2])
  assert result['custom_success']==last_success
  reader=io.get_reader(ep/'episode.mp4');meta=reader.get_meta_data();decoded=sum(1 for _ in reader);reader.close()
  assert decoded==len(logs)
  state=np.load(ep/'initial-state.npy')
  assert hashlib.sha256(state.astype('<f8').tobytes()).hexdigest()==initial['initial_state_sha256']
  rows.append({'run':run,'episode':ep.name,'state':result['state'],'target':target,'success':last_success,
   'steps':len(logs)-1,'final_dz':logs[-1]['truth'][target]['position'][2]-zref,'hold':hold,'max_other_dz':max_other_dz,
   'initial_state_sha256':initial['initial_state_sha256'],'video_frames':decoded,'video_codec':meta.get('codec'),
   'video_pixel_format':meta.get('pix_fmt'),'final_stage':logs[-1]['stage'],'initial_objects':initial['objects']})
final=[r for r in rows if r['run']=='final-v2']
assert len(final)==20 and len({r['initial_state_sha256'] for r in final})==10
for index in range(10,20):
 pair=[r for r in final if r['state']==index];assert len(pair)==2 and pair[0]['initial_state_sha256']==pair[1]['initial_state_sha256']
report={'episodes':rows,'final_successes':sum(r['success'] for r in final),'final_attempts':len(final),'final_distinct_states':10,
 'initial_validity':'all initial z=.93; settled z within2mm of .92; XY drift<2mm; separation>15cm',
 'all_video_frames_decoded':sum(r['video_frames'] for r in rows),'final_steps_range':[min(r['steps'] for r in final),max(r['steps'] for r in final)],
 'final_dz_range':[min(r['final_dz'] for r in final),max(r['final_dz'] for r in final)]}
(root/'evidence-audit.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='episodes'},indent=2))
