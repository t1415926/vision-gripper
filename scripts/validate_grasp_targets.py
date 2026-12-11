"""Execute an immutable predeclared debug-only plan once; no retries or seed search."""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
from vision_arm.data_generation.layouts import get_layout,split_for
from scripts.register_scene import register

def run(plan_path, output):
    plan_path=Path(plan_path);plan=json.loads(plan_path.read_text());out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    (out/'plan.json').write_bytes(plan_path.read_bytes())
    (out/'plan.sha256').write_text(hashlib.sha256(plan_path.read_bytes()).hexdigest()+'\n')
    for spec in plan['scene_specs']:
        if plan.get('reuse_registered_scenes'):
            if get_layout(spec['scene_id'])['spec']!=spec:raise ValueError('Registered spec differs from plan')
        else:
            register(spec,True)
    rows=[]
    for row in plan['episodes']:
        layout=get_layout(row['scene_id'])
        if split_for(layout,row['initial_state'])!='debug':raise ValueError('Only development debug states permitted')
        episode=out/row['id']
        command=[sys.executable,'scripts/generate_dataset.py','--scene',row['scene_id'],'--target',row['target'],'--initial-state',str(row['initial_state']),'--output',str(episode)]
        with (out/(row['id']+'.log')).open('x') as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        report={**row,'returncode':result.returncode,'directory':str(episode)}
        if (episode/'result.json').exists():report.update(json.loads((episode/'result.json').read_text()))
        else:report['custom_success']=False;report['outcome_class']='simulation_or_setup_error'
        if report.get('path'):
            with (out/(row['id']+'-audit.log')).open('x') as log:
                check=subprocess.run([sys.executable,'scripts/validate_collected_episode.py',str(episode),'--output',str(episode/'replay-audit.json')],stdout=log,stderr=subprocess.STDOUT)
            report['replay_audit_returncode']=check.returncode
        rows.append(report)
        (out/'results.json').write_text(json.dumps(rows,indent=2))
        print(row['id'],report.get('custom_success'),report.get('detail'),flush=True)
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.plan,a.output)
