"""Validate a scene spec locally; --write registers new scene files exclusively."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import yaml
from vision_arm.data_generation.scene_spec import validate_spec, render_bddl
from vision_arm.data_generation.layouts import ROOT

def register(spec, write=False):
    targets = validate_spec(spec)
    if spec['jitter_xy_m'] <= 0:
        raise ValueError('LIBERO region geoms require positive jitter_xy_m; use at least 0.000001 m')
    bddl = render_bddl(spec)
    name = spec['scene_id']
    entry = dict(scene_id=name, task='grasp_lift', bddl=f'configs/scenes/{name}.bddl',
        bddl_sha256=hashlib.sha256(bddl.encode()).hexdigest(), targets=targets,
        centers_xy=[o['xy'] for o in spec['objects']], jitter_xy_m=spec['jitter_xy_m'],
        minimum_separation_m=spec['minimum_separation_m'], initial_seeds=spec['initial_seeds'],
        splits=spec['splits'], object_geometry='configured_primitives', expert='geometry-fsm-v4', spec=spec)
    if not write:
        return entry
    registry = ROOT/'configs/scenes/layouts.json'
    lock = registry.with_suffix('.lock')
    with lock.open('x') as handle:
        handle.write(str(os.getpid()))
    try:
        entries = json.loads(registry.read_text())
        bpath = ROOT/entry['bddl']
        cpath = ROOT/f'configs/data_generation/{name}.yaml'
        if name in entries or bpath.exists() or cpath.exists():
            raise ValueError('Scene already exists; use a new scene_id, never overwrite')
        config = yaml.safe_load((ROOT/'configs/data_generation/grasp_cube_wrist.yaml').read_text())
        config.update(task_name=name, target=targets[0], output_dir=f'/aidata/Dts/vison-arm/data/{name}',
            instruction='Grasp the masked object and lift it above the table.')
        with bpath.open('x') as f: f.write(bddl)
        with cpath.open('x') as f: yaml.safe_dump(config, f, sort_keys=False)
        entries[name] = entry
        temporary = registry.with_suffix('.json.pending')
        with temporary.open('x') as f:
            json.dump(entries,f,indent=2); f.flush(); os.fsync(f.fileno())
        os.replace(temporary,registry) # Publish registry last; interrupted files are never registered.
    finally:
        lock.unlink()
    return entry

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('spec'); p.add_argument('--write',action='store_true')
    a=p.parse_args()
    print(json.dumps(register(json.loads(Path(a.spec).read_text()),a.write),indent=2))
