import csv
import json
from collections import defaultdict
from .runner import save_json

def summarize(rows,folder):
    groups=defaultdict(list)
    for row in rows:
        if row['result'].get('mode') in ('preview','motion_preview','replay'): continue
        c=json.loads((folder/row['run_id']/'config.json').read_text())
        model=dict(row['model'])
        if c.get('scene',{}).get('motion',{}).get('enabled'): model['evaluation_motion']=c['scene']['motion']
        key=(json.dumps(model,sort_keys=True),c['empty_mask_policy'])
        groups[key].append(row['result'])
    table=[]
    for (model,policy),runs in groups.items():
        row=dict(model=model,empty_mask_policy=policy,denominator=len(runs))
        for reason in ('success','wrong_target','target_lost','timeout','error','cancelled','environment_done'):
            row[reason]=sum(r['reason']==reason for r in runs)
        row['visible_observations']=sum(r['visible_observations'] for r in runs)
        row['observation_denominator']=sum(r['observation_count'] for r in runs)
        row['empty_queries']=sum(r['empty_queries'] for r in runs)
        row['query_denominator']=sum(r['query_count'] for r in runs)
        samples=[]
        for r in runs:
            events=[json.loads(x) for x in (folder/r['run_id']/'events.jsonl').read_text().splitlines()]
            samples.extend(e['timing']['end_to_end'] for e in [x for x in events if x['event']=='query'][r['warmup_queries_excluded']:])
        import numpy as np
        row.update(latency_n=len(samples),latency_p50=float(np.percentile(samples,50)) if samples else None,latency_p95=float(np.percentile(samples,95)) if samples else None)
        table.append(row)
    save_json(folder/'summary.json',table)
    if table:
        with (folder/'summary.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
