"""Pinned scene registry; target-independent initial-state splits."""
from pathlib import Path
import json
import hashlib
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[2]

@lru_cache(maxsize=1)
def _registry():
    entries=json.loads((ROOT/'configs/scenes/layouts.json').read_text())
    for name,item in entries.items():
        if item['scene_id']!=name or item['task']!='grasp_lift' or item['object_geometry'] not in ('axis_aligned_40mm_cube','configured_primitives'):
            raise ValueError('Unsupported registered scene contract')
        if len(set(item['targets']))!=len(item['targets']) or len(item['targets'])<1:
            raise ValueError('Invalid targets')
        seeds=item['initial_seeds'];indices=[i for values in item['splits'].values() for i in values]
        if len(set(seeds))!=len(seeds) or sorted(indices)!=list(range(len(seeds))):
            raise ValueError('Seeds/splits must be unique complete disjoint partitions')
    return entries

def get_layout(name):
    if name not in _registry():raise ValueError('Unknown scene: '+name)
    item=json.loads(json.dumps(_registry()[name]))
    path=(ROOT/item['bddl']).resolve()
    if ROOT not in path.parents or hashlib.sha256(path.read_bytes()).hexdigest()!=item['bddl_sha256']:
        raise ValueError('Scene definition hash mismatch: '+name)
    if 'spec' in item:
        from .scene_spec import validate_spec, render_bddl
        if validate_spec(item['spec']) != item['targets'] or item['scene_id'] != item['spec']['scene_id']:
            raise ValueError('Scene specification identity mismatch')
        if item['initial_seeds'] != item['spec']['initial_seeds'] or item['splits'] != item['spec']['splits']:
            raise ValueError('Scene specification split mismatch')
        if path.read_text() != render_bddl(item['spec']):
            raise ValueError('BDDL does not match scene specification')
    return item

def list_layouts():return [get_layout(name) for name in _registry()]

def split_for(layout,index):
    for split,indices in layout['splits'].items():
        if index in indices:return split
    raise ValueError('Initial state not in split manifest')

def collection_plan(scene_ids=None,split='train'):
    """No simulation or data creation; targets of one initial state stay grouped."""
    rows=[]
    for name in scene_ids or [x['scene_id'] for x in list_layouts()]:
        item=get_layout(name)
        if split not in item['splits']:raise ValueError('Unknown split')
        for index in item['splits'][split]:
            group=f'{name}:{item["bddl_sha256"]}:{item["initial_seeds"][index]}'
            for target in item['targets']:
                rows.append(dict(scene_id=name,task='grasp_lift',initial_state=index,seed=item['initial_seeds'][index],
                    target=target,split=split,planned_scene_group=group))
    return rows
