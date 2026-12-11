"""Wait for immutable final qualification, then collect exact quotas and publish."""
import json,os,subprocess,sys,time
from pathlib import Path
from collections import Counter
from vision_arm.data_generation.suspended_dataset import read,save,sha
from scripts.collect_spatial_v2 import verify,FAMILIES,pin_sources
ROOT=Path('/aidata/Dts/vison-arm')
qualification=ROOT/'outputs/spatial-v2-final-qualification-20261117'
campaign=ROOT/'outputs/spatial-v2-full-20261117'
legacy=ROOT/'outputs/spatial-v2-legacy-300-20261117'
delivery=ROOT/'outputs/spatial-v2-dataset-12300-20261117'
progress=ROOT/'outputs/spatial-v2-launch-status.json'

def update(stage,**extra):save(progress,dict(stage=stage,pid=os.getpid(),updated_at=time.time(),**extra))

def main():
    update('waiting_for_qualification',qualification=str(qualification),campaign=str(campaign))
    while not (qualification/'completion.json').exists():
        if (qualification/'STOP').exists():raise RuntimeError('Qualification stopped')
        time.sleep(10)
    completion=read(qualification/'completion.json')
    if completion['reason']!='quota_complete':raise RuntimeError('Qualification incomplete: '+str(completion))
    verify(qualification)
    states=[read(p) for p in (qualification/'states').glob('*.json')]
    good=[s for s in states if s['status']=='success']
    expected={f:30 for f in FAMILIES}
    if dict(Counter(s['family'] for s in good))!=expected:raise RuntimeError('Missing physical qualification quotas')
    if not (legacy/'training-manifest.json').exists():raise RuntimeError('Legacy manifest incomplete')
    update('qualified',physical_successes=120,qualification=str(qualification))
    env=os.environ.copy();env.update(PYTHONPATH=str(ROOT),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    command=[sys.executable,str(ROOT/'scripts/collect_spatial_v2.py')]
    if not campaign.exists():
        with (ROOT/'outputs/spatial-v2-full-init.log').open('x') as log:
            subprocess.run(command+['init','--output',str(campaign),'--quota','3000'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    update('full_collection',campaign=str(campaign),target_per_family=3000,slots=16)
    with (campaign/'scheduler.log').open('a') as log:
        subprocess.run(command+['run','--output',str(campaign),'--gpus','0','1','2','3','--workers-per-gpu','4'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    c=read(campaign/'completion.json')
    if c['reason']!='quota_complete':raise RuntimeError('Collection halted: '+str(c))
    update('publishing_combined_dataset',output=str(delivery))
    with (campaign/'combined-publish.log').open('a') as log:
        subprocess.run([sys.executable,str(ROOT/'scripts/finalize_spatial_v2.py'),'--campaign',str(campaign),'--legacy',str(legacy),'--output',str(delivery)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    update('complete',dataset=str(delivery),retained=12300)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        update('halted',error=f'{type(exc).__name__}: {exc}')
        raise
