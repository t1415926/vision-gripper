"""Read all attempts, including rejected/partial ones. Never selects only successes."""
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from scripts.validate_collected_episode import audit

def summarize(roots,output):
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for root in (Path(r).resolve() for r in roots):
        planned=json.loads((root/'plan.json').read_text())
        for ep in planned['episodes']:
            d=root/ep['id'];r=dict(batch=root.name,**ep,directory=str(d))
            diagnostics=[json.loads(x) for x in (d/'diagnostics.jsonl').read_text().splitlines()] if (d/'diagnostics.jsonl').exists() else []
            obs=[x for x in diagnostics if x['event']=='observation'];acts=[x for x in diagnostics if x['event']=='action_intent']
            r['executed_observation_transitions']=max(0,len(obs)-1)
            r['physical_success_observed']=bool(obs and obs[-1]['evaluation']['custom_success'])
            if (d/'result.json').exists():
                result=json.loads((d/'result.json').read_text());r.update(termination_reason=result['termination_reason'],detail=result.get('detail'),custom_success=result['custom_success'],published=bool(result.get('path')),path=result.get('path'))
                if r['published']:
                    checked=audit(d)
                    (out/(root.name+'-'+ep['id']+'-audit.json')).write_text(json.dumps(checked,indent=2))
                    q=json.loads((d/'preview/quality.json').read_text());r.update(data_status=q['data_status'],video_status=q['visualization']['status'],default_index_count=checked['default_success_index_count'],frame_digests=checked['lossless_frame_digests_checked'],action_pairs=checked['exact_action_pairs_checked'])
            else:
                error=json.loads((d/'error.json').read_text()) if (d/'error.json').exists() else {}
                r.update(published=False,custom_success=False,termination_reason=error.get('termination_reason','missing_result'),detail=error.get('detail',''))
            if obs:
                final=obs[-1]['evaluation'];r['final_evaluation']=final
                if len(obs)>20:
                    t=obs[20]['diagnostic_truth'][ep['target']]
                    r['baseline_body_velocity']=t.get('body_velocity')
                    r['baseline_rotation']=t.get('rotation')
                r['maximum_distractor_displacement_m']=max([v for o in obs for v in o['evaluation'].get('distractor_displacement_m',{}).values()] or [0.])
            r['classification']=('verified_success' if r['published'] and r['custom_success'] and r.get('data_status')=='valid' and r.get('video_status')=='pass' else 'published_task_failure' if r['published'] else 'physical_success_storage_failure' if r['physical_success_observed'] else 'rejected_before_action' if obs and not acts else 'setup_error' if not obs else 'incomplete_attempt')
            rows.append(r)
    (out/'all-attempts.json').write_text(json.dumps(rows,indent=2))
    counts={}
    for r in rows:
        key=r['batch']+'/'+r['category'];counts.setdefault(key,Counter())[r['classification']]+=1
    (out/'counts.json').write_text(json.dumps(counts,indent=2))
    return rows

def stage_sheet(row,output):
    d=Path(row['directory']);records=[json.loads(x) for x in (d/'diagnostics.jsonl').read_text().splitlines()];acts=[x for x in records if x['event']=='action_intent']
    selected=[0]
    for stage in ('descend','close','lift','hold'):
        indices=[a['step'] for a in acts if a['stage']==stage]
        if indices:selected.append(indices[len(indices)//2])
    selected.append(len(acts));video=d/'preview/paired-overlay.mp4';cap=cv2.VideoCapture(str(video));images=[]
    for frame in selected:
        cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,image=cap.read()
        if not ok:raise ValueError('Cannot decode stage frame')
        images.append(image)
    cap.release();cv2.imwrite(str(output),np.concatenate(images,axis=0))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',action='append',required=True);p.add_argument('--output',required=True);a=p.parse_args();rows=summarize(a.root,a.output)
    latest=a.root[-1].rstrip('/').split('/')[-1]
    for category in ('butter','cream_cheese','box','cylinder'):
        candidates=[r for r in rows if r['category']==category and r['classification']=='verified_success']
        if candidates:stage_sheet(candidates[-1],Path(a.output)/(category+'-stages.png'))
    print(json.dumps(Counter(r['classification'] for r in rows),indent=2))
