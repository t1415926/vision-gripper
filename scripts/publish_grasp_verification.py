"""Promote complete predeclared successful development batches, with exact spec evidence."""
import argparse,hashlib,json
from pathlib import Path
from vision_arm.data_generation.layouts import get_layout
from vision_arm.datasets.writer import atomic_json
from scripts.validate_collected_episode import audit

def publish(summary,batches,output):
    rows=json.loads(Path(summary).read_text());selected=[r for r in rows if r['batch'] in batches]
    if set(batches)!={r['batch'] for r in selected}:raise ValueError('Missing batch')
    if not selected or any(r['classification']!='verified_success' for r in selected):raise ValueError('Entire declared promotion batch must pass; no filtering failed seeds')
    for category in ('butter','cream_cheese','box','cylinder'):
        cases=[r for r in selected if r['category']==category]
        if len([r for r in cases if not r['clutter']])<3 or not any(r['clutter'] for r in cases):raise ValueError('Missing single-target or clutter evidence for '+category)
    verified=[]
    for r in selected:
        item=get_layout(r['scene_id'])
        if item.get('expert')!='geometry-fsm-v4':continue
        checked=audit(r['directory'])
        if not checked['custom_success'] or checked['default_success_index_count']!=1:raise ValueError('Physical/index audit mismatch')
        verified.append(dict(scene_id=r['scene_id'],target=r['target'],initial_state=r['initial_state'],expert_version=item['expert'],bddl_sha256=item['bddl_sha256'],spec_sha256=hashlib.sha256(json.dumps(item.get('spec',{}),sort_keys=True).encode()).hexdigest(),evidence_hdf5=r['path'],evidence_sha256=hashlib.sha256(Path(r['path']).read_bytes()).hexdigest(),quality_report=str(Path(r['directory'])/'preview/quality.json'),scope='Only listed configuration; not a general success guarantee'))
    manifest=dict(verification_version=1,source_summary=str(Path(summary).resolve()),source_summary_sha256=hashlib.sha256(Path(summary).read_bytes()).hexdigest(),promoted_batches=batches,verified=verified)
    atomic_json(Path(output),manifest)
    return manifest
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--summary',required=True);p.add_argument('--batch',action='append',required=True);p.add_argument('--output',required=True);a=p.parse_args();m=publish(a.summary,a.batch,a.output);print(len(m['verified']),'verified configurations')
