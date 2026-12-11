"""Simulator-free declarative tabletop scene specification and BDDL generation."""
import math
import re

TABLE_STYLES = ('base', 'blue', 'warm')
DISTRACTOR_ASSETS = ('butter', 'cream_cheese', 'chocolate_pudding', 'alphabet_soup', 'tomato_sauce')
FLOORS = ('dark', 'rustic', 'light-gray', 'white-marble', 'wood-plank', 'brown-ceramic', 'gray-ceramic', 'tile_grigia_caldera')
WALLS = ('light-blue', 'dark-blue', 'dark-gray-plaster', 'gray-plaster', 'dark-green', 'light-gray-plaster', 'ceramic', 'white', 'yellow-linen')

def _numbers(values, length, low, high):
    return isinstance(values, list) and len(values) == length and all(type(v) in (int, float) and math.isfinite(v) and low <= v <= high for v in values)

def validate_spec(spec):
    expected = {'scene_id', 'table_style', 'floor_style', 'wall_style', 'jitter_xy_m', 'minimum_separation_m', 'objects', 'initial_seeds', 'splits'}
    if not isinstance(spec, dict) or set(spec) != expected:
        raise ValueError('Scene spec fields must be exactly '+str(sorted(expected)))
    if not isinstance(spec['scene_id'], str) or not re.fullmatch('[a-z][a-z0-9_]{2,63}', spec['scene_id']):
        raise ValueError('Invalid scene_id')
    if spec['table_style'] not in TABLE_STYLES or spec['floor_style'] not in FLOORS or spec['wall_style'] not in WALLS:
        raise ValueError('Unsupported table/floor/wall style')
    j, clearance = spec['jitter_xy_m'], spec['minimum_separation_m']
    if not _numbers([j, clearance], 2, 0, .4) or j > .02 or clearance < .12:
        raise ValueError('Require jitter 0..0.02 m and minimum separation 0.12..0.4 m')
    objects = spec['objects']
    if not isinstance(objects, list) or not 1 <= len(objects) <= 7:
        raise ValueError('Require 1..7 objects')
    names, targets = set(), []
    for obj in objects:
        if not isinstance(obj, dict) or set(obj) - {'yaw_rad','yaw_range_rad'} != {'name','role','asset','size','rgba','xy'}:
            raise ValueError('Object fields: name, role, asset, size, rgba, xy')
        if 'yaw_range_rad' in obj:
            bounds=obj['yaw_range_rad']
            if 'yaw_rad' in obj or not _numbers(bounds,2,-math.pi,math.pi) or bounds[0]>bounds[1]:
                raise ValueError('yaw_range_rad requires ordered radians [-pi,pi], exclusive with yaw_rad')
        if 'yaw_rad' in obj and not _numbers([obj['yaw_rad']],1,-math.pi,math.pi):
            raise ValueError('yaw_rad must be finite in [-pi,pi] radians')
        name = obj['name']
        if not isinstance(name, str) or not re.fullmatch('[a-z][a-z0-9_]{0,47}', name) or name in names:
            raise ValueError('Duplicate or invalid object name')
        names.add(name)
        if obj['role'] not in ('target', 'distractor') or not _numbers(obj['xy'], 2, -.30, .30):
            raise ValueError('Invalid object role/xy')
        if obj['asset'] in ('box', 'cylinder'):
            if not _numbers(obj['size'], 3 if obj['asset']=='box' else 2, .015, .025):
                raise ValueError('Primitive half sizes/radius must be 0.015..0.025 m')
            if not _numbers(obj['rgba'], 4, 0, 1) or obj['rgba'][3] != 1:
                raise ValueError('Primitive rgba must be opaque')
        elif obj['asset'] in DISTRACTOR_ASSETS:
            if obj['size'] is not None or obj['rgba'] is not None or (obj['role']=='target' and (obj['asset'] not in ('butter','cream_cheese') or not ({'yaw_rad','yaw_range_rad'} & set(obj)))):
                raise ValueError('Native targets require audited strategy and explicit yaw_rad; native size/material required')
        else:
            raise ValueError('Unsupported asset')
        if obj['role'] == 'target': targets.append(name)
    if not targets: raise ValueError('At least one target required')
    for i, obj in enumerate(objects):
        for other in objects[i+1:]:
            # Conservative lower bound for independently jittered centers.
            if math.dist(obj['xy'], other['xy']) - 2*math.sqrt(2)*j < clearance:
                raise ValueError('Placement regions cannot guarantee minimum center separation')
    seeds = spec['initial_seeds']; splits = spec['splits']
    if not isinstance(seeds,list) or not seeds or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('Seeds must be unique uint32 integers')
    if not isinstance(splits,dict) or set(splits) != {'debug','train','validation','test'} or any(not isinstance(x,list) for x in splits.values()):
        raise ValueError('Require debug/train/validation/test lists')
    indices = [i for xs in splits.values() for i in xs]
    if any(type(i) is not int for i in indices) or sorted(indices) != list(range(len(seeds))):
        raise ValueError('Splits must be complete disjoint integer indices')
    return targets

def category(obj):
    return 'configured_primitive' if obj['asset'] in ('box','cylinder') else obj['asset']

def render_bddl(spec):
    targets = validate_spec(spec); j = spec['jitter_xy_m']
    regions = ['(goal_region (:target main_table) (:ranges ((0.32 0.32 0.36 0.36))))']
    for obj in spec['objects']:
        x,y = obj['xy']; bounds = ' '.join(f'{v:.6f}' for v in (x-j,y-j,x+j,y+j))
        regions.append(f'({obj["name"]}_region (:target main_table) (:ranges (({bounds}))))')
    groups = {}
    for obj in spec['objects']: groups.setdefault(category(obj), []).append(obj['name'])
    objects = ' '.join(' '.join(names)+' - '+asset for asset,names in groups.items())
    initial = ' '.join(f'(On {o["name"]} main_table_{o["name"]}_region)' for o in spec['objects'])
    return ('(define (problem LIBERO_Tabletop_Manipulation)\n (:domain robosuite)\n'
        ' (:language Grasp the masked target and lift it)\n (:regions '+' '.join(regions)+')\n'
        ' (:fixtures main_table - table)\n (:objects '+objects+')\n'
        ' (:obj_of_interest '+' '.join(targets)+')\n (:init '+initial+')\n'
        f' (:goal (And (On {targets[0]} main_table_goal_region)))\n)\n')
