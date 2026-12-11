"""Publish a combined dataset only after all four expert quotas are fulfilled."""
import argparse,json
from pathlib import Path
from collections import Counter
from vision_arm.data_generation.suspended_dataset import read,save,publish,sha

def finalize(campaign,legacy,output):
    campaign=Path(campaign).resolve();legacy=Path(legacy).resolve();output=Path(output).resolve()
    good=[read(p) for p in sorted((campaign/'states').glob('*.json')) if read(p)['status']=='success']
    counts=Counter(s['family'] for s in good)
    required={f:3000 for f in ('tilted','side','geometry','intercept')}
    if dict(counts)!=required:raise ValueError('New expert quota incomplete: '+str(dict(counts)))
    old=read(legacy/'successful-trajectories.json')
    if len(old)!=300 or read(legacy/'cleaning-report.json')['independently_reaudited']!=300:raise ValueError('Legacy cleaning incomplete')
    states=[dict(s,family='legacy_top') for s in old]+good
    output.mkdir(parents=True,exist_ok=False);(output/'states').mkdir()
    for s in states:save(output/'states'/(s['id']+'.json'),s)
    plan=dict(attempts=states,timing_mode='synchronous; simulation pauses during inference')
    save(output/'dataset-contract.json',dict(expected=12300,source_campaign=str(campaign),source_legacy=str(legacy),
       per_family={'legacy_top':300,**required},source_campaign_sha256=sha(campaign/'campaign.json')))
    report=publish(output,plan)
    save(output/'READY.json',dict(episodes=12300,per_family={'legacy_top':300,**required},
       training_manifest_sha256=sha(output/'training-manifest.json')))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',required=True);p.add_argument('--legacy',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    print(json.dumps(finalize(a.campaign,a.legacy,a.output),indent=2))
