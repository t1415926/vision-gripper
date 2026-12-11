"""Expand a tabletop recipe to reviewable scene specs and batch configs; no simulation."""
import argparse
import copy
import hashlib
import json
import random
from pathlib import Path
import yaml
from vision_arm.data_generation.scene_spec import validate_spec, render_bddl
from vision_arm.data_generation.experts.geometry import select_geometry


def expand(recipe):
    expected={'version','name','scene_prefix','combination_seed','object_counts','table_styles',
              'instruction','initial_states','placement','appearance','expert_by_asset','object_sets'}
    if set(recipe)!=expected or recipe['version']!=1: raise ValueError('Unknown recipe fields/version')
    states=recipe['initial_states']; placement=recipe['placement']; appearance=recipe['appearance']
    if set(states['split_counts'])!={'debug','train','validation','test'}: raise ValueError('Require all four splits')
    if sum(states['split_counts'].values())!=states['count']: raise ValueError('Split counts must cover initial states')
    if any(type(v) is not int or v<0 for v in states['split_counts'].values()): raise ValueError('Invalid split counts')
    if set(states['collection_splits'])-{'debug','train'}: raise ValueError('Only debug/train collection configs are emitted')
    if placement['native_distractor_yaw']!='asset_default': raise ValueError('Native distractors retain asset orientation semantics')
    splits={};offset=0
    for split in ('debug','train','validation','test'):
        splits[split]=list(range(offset,offset+states['split_counts'][split]));offset+=states['split_counts'][split]
    scenes=[];seen=set()
    for count in recipe['object_counts']:
        if type(count) is not int or not 3<=count<=7: raise ValueError('Object counts must be 3..7')
        for table in recipe['table_styles']:
            for group,pool in recipe['object_sets'].items():
                scene_id=f"{recipe['scene_prefix']}_{group}_{table}_n{count}"
                if scene_id in seen: raise ValueError('Duplicate scene '+scene_id)
                seen.add(scene_id)
                seed=int.from_bytes(hashlib.sha256(f"{recipe['combination_seed']}:{scene_id}".encode()).digest()[:8],'big')
                rng=random.Random(seed)
                targets=[o for o in pool if o['role']=='target']
                minimum=placement['minimum_targets']
                if not 2<=minimum<=count or len(targets)<minimum or len(pool)<count: raise ValueError('Insufficient objects/targets')
                chosen=rng.sample(targets,minimum)
                chosen+=rng.sample([o for o in pool if o not in chosen],count-minimum)
                rng.shuffle(chosen)
                slots=rng.sample(placement['slots_xy'],count)
                objects=[];bindings={};signatures=set()
                for profile,xy in zip(chosen,slots):
                    obj=copy.deepcopy(profile);obj['xy']=xy
                    signature=json.dumps([obj['asset'],obj['size'],obj['rgba']],sort_keys=True)
                    if signature in signatures: raise ValueError('Objects must differ in geometry or color')
                    signatures.add(signature)
                    if obj['role']=='target':
                        obj['yaw_range_rad']=placement['target_yaw_range_rad']
                        binding=recipe['expert_by_asset'][obj['asset']]
                        if binding['expert']=='geometry-fsm-v4': select_geometry(obj)
                        bindings[obj['name']]=copy.deepcopy(binding)
                    elif obj['asset'] in ('box','cylinder'):
                        obj['yaw_range_rad']=placement['target_yaw_range_rad']
                    objects.append(obj)
                base=states['seed_base']+len(scenes)*states['count']
                spec={'scene_id':scene_id,'table_style':table,
                    'floor_style':appearance['floor_styles'][len(scenes)%len(appearance['floor_styles'])],
                    'wall_style':appearance['wall_styles'][(len(scenes)//len(appearance['floor_styles']))%len(appearance['wall_styles'])],
                    'jitter_xy_m':placement['jitter_xy_m'],'minimum_separation_m':placement['minimum_separation_m'],
                    'objects':objects,'initial_seeds':list(range(base,base+states['count'])),'splits':copy.deepcopy(splits)}
                validate_spec(spec);render_bddl(spec)
                scenes.append({'spec':spec,'expert_bindings':bindings,'object_set':group,'validation_status':'static_only'})
    batches={split:{'name':recipe['name']+'_'+split,'jobs':[]} for split in states['collection_splits']}
    for entry in scenes:
        spec=entry['spec'];groups={}
        for target,binding in entry['expert_bindings'].items():
            key=(binding['expert'],tuple(binding['plugins']))
            groups.setdefault(key,[]).append(target)
        for split,batch in batches.items():
            for (expert,plugins),targets in groups.items():
                batch['jobs'].append({'config':'configs/data_generation/'+spec['scene_id']+'.yaml',
                    'initial_states':spec['splits'][split],'targets':targets,'expert':expert,'plugins':list(plugins),'repeat':1})
    return scenes,batches


def prepare(config, output):
    config=Path(config);recipe=yaml.safe_load(config.read_text());scenes,batches=expand(recipe)
    out=Path(output);out.mkdir(parents=True,exist_ok=False);(out/'scene_specs').mkdir()
    for entry in scenes:
        spec=entry['spec'];(out/'scene_specs'/(spec['scene_id']+'.json')).write_text(json.dumps(spec,indent=2)+'\n')
    for split,batch in batches.items():
        (out/('batch-'+split+'.yaml')).write_text(yaml.safe_dump(batch,sort_keys=False))
    summary={'scene_templates':len(scenes),'objects_per_scene':sorted({len(e['spec']['objects']) for e in scenes}),
        'initial_states':sum(len(e['spec']['initial_seeds']) for e in scenes),
        'candidate_episodes_by_split':{s:sum(len(e['expert_bindings'])*len(e['spec']['splits'][s]) for e in scenes)
                                     for s in ('debug','train','validation','test')},
        'static_validation':'passed','physics_validation':'not_run','registered':False}
    manifest={'recipe_sha256':hashlib.sha256(config.read_bytes()).hexdigest(),'recipe':recipe,'summary':summary,'scenes':scenes}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();prepare(a.config,a.output)
