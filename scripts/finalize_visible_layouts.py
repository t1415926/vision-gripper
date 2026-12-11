"""Build a new manifest from measured all-target-visible debug/train states."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import yaml
from vision_arm.data_generation.scene_spec import validate_spec,render_bddl
from vision_arm.data_generation.visibility import load_policy


def build(source, reports):
    result=copy.deepcopy(source);scenes=[];stats=[]
    for original in source['scenes']:
        old=original['spec'];report=reports[old['scene_id']]
        expected=old['splits']['debug']+old['splits']['train']
        if not report['complete'] or [r['initial_state'] for r in report['rows']]!=expected:
            raise ValueError('Incomplete qualification: '+old['scene_id'])
        rows={r['initial_state']:r for r in report['rows']};good=[]
        for i in expected:
            r=rows[i]
            if r['seed']!=old['initial_seeds'][i]:raise ValueError('Qualification seed mismatch')
            passed=(not r.get('error') and set(r.get('targets',{}))==set(original['expert_bindings'])
                and all(t['policy']==load_policy() and t['pass'] and
                    all(v['mask_valid'] and v['visible_pixels']>=load_policy()['minimum_visible_pixels']
                        for v in t['cameras'].values()) and set(t['cameras'])==set(load_policy()['required_cameras'])
                    for t in r.get('targets',{}).values()))
            if r['passed']!=passed:raise ValueError('Inconsistent qualification result')
            if passed:good.append(i)
        selected={split:[i for i in old['splits'][split] if i in good] if split in ('debug','train')
                  else old['splits'][split] for split in ('debug','train','validation','test')}
        if not selected['train'] or not selected['debug']:
            raise ValueError('No qualified debug/train states: '+old['scene_id'])
        ab=report.get('ab_reset',[])
        if len(ab)!=2 or len({a['state_sha256'] for a in ab})!=1 or not all(a['visibility']['pass'] for a in ab):
            raise ValueError('Missing same-state A/B reset proof')
        entry=copy.deepcopy(original);spec=entry['spec']
        spec['scene_id']=old['scene_id'].replace('candidate_v2_','combo_v2_')
        indices=[i for values in selected.values() for i in values]
        spec['initial_seeds']=[old['initial_seeds'][i] for i in indices]
        mapping={i:j for j,i in enumerate(indices)}
        spec['splits']={s:[mapping[i] for i in values] for s,values in selected.items()}
        validate_spec(spec)
        if render_bddl(spec)!=render_bddl(old):raise ValueError('Final rendered scene differs from tested geometry')
        entry['validation_status']='initial_visibility_passed_all_planned_targets'
        entry['qualification']={'candidate_scene':old['scene_id'], 'old_to_new_state':mapping,
            'excluded_debug_train_states':[i for i in expected if i not in good],
            'validation_test_visibility':'not_checked','policy':load_policy()}
        scenes.append(entry)
        stats.append({'scene_id':spec['scene_id'],'objects':len(spec['objects']),
            'debug_states':len(selected['debug']),'train_states':len(selected['train']),
            'excluded_states':len(expected)-len(good),'train_attempts':len(selected['train'])*len(entry['expert_bindings'])})
    result['scenes']=scenes
    result['summary']={'scene_templates':len(scenes),'objects_per_scene':sorted({len(s['spec']['objects']) for s in scenes}),
        'train_attempts':sum(s['train_attempts'] for s in stats),'train_states':sum(s['train_states'] for s in stats),
        'excluded_debug_train_states':sum(s['excluded_states'] for s in stats),
        'visibility':'all_planned_targets_passed_both_views_at_reset',
        'grasp_success_validation':'not_run','validation_test_visibility':'not_checked','scenes':stats}
    return result


def finalize(manifest,qualification,output):
    source=json.loads(Path(manifest).read_text());folder=Path(qualification)
    reports={e['spec']['scene_id']:json.loads((folder/(e['spec']['scene_id']+'.json')).read_text()) for e in source['scenes']}
    result=build(source,reports)
    result['qualification_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob('*.json'))}
    root=Path(output);root.mkdir(parents=True,exist_ok=False);(root/'scene_specs').mkdir()
    (root/'manifest.json').write_text(json.dumps(result,indent=2))
    for e in result['scenes']:(root/'scene_specs'/(e['spec']['scene_id']+'.json')).write_text(json.dumps(e['spec'],indent=2))
    for split in ('debug','train'):
        jobs=[]
        for e in result['scenes']:
            for target,binding in e['expert_bindings'].items():
                jobs.append({'config':'configs/data_generation/'+e['spec']['scene_id']+'.yaml',
                    'targets':[target],'initial_states':e['spec']['splits'][split],
                    'expert':binding['expert'],'plugins':binding['plugins'],'repeat':1})
        (root/('batch-'+split+'.yaml')).write_text(yaml.safe_dump({'name':'visible_v2_'+split,'jobs':jobs},sort_keys=False))
    print(json.dumps(result['summary'],indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True)
    p.add_argument('--qualification',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    finalize(a.manifest,a.qualification,a.output)
