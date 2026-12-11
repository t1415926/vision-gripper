from pathlib import Path
from copy import deepcopy
import yaml
import pytest
from scripts.prepare_environment_combinations import expand,prepare
from vision_arm.data_generation.scene_spec import validate_spec

ROOT=Path(__file__).resolve().parents[1]
def recipe(): return yaml.safe_load((ROOT/'configs/environment_combinations/tabletop_v1.yaml').read_text())

def test_all_combinations_deterministic_and_separated():
    first,batches=expand(recipe());assert (first,batches)==expand(recipe())
    assert len(first)==60 and {len(e['spec']['objects']) for e in first}=={3,4,5,6,7}
    ids=set();seeds=set()
    for entry in first:
        spec=entry['spec'];assert spec['scene_id'] not in ids;ids.add(spec['scene_id'])
        assert not seeds.intersection(spec['initial_seeds']);seeds.update(spec['initial_seeds'])
        assert set(validate_spec(spec))==set(entry['expert_bindings'])
        assert len(entry['expert_bindings'])>=2
        assert sorted(i for indices in spec['splits'].values() for i in indices)==list(range(64))
    assert len(seeds)==3840
    assert set(batches)=={'debug','train'}
    assert all(job['initial_states']==list(range(4,52)) for job in batches['train']['jobs'])
    seven=next(e['spec'] for e in first if len(e['spec']['objects'])==7)
    invalid=deepcopy(seven);invalid['objects'].append(deepcopy(invalid['objects'][0]))
    with pytest.raises(ValueError,match='1..7'):validate_spec(invalid)

def test_export_is_non_destructive_and_no_registration(tmp_path):
    registry=ROOT/'configs/scenes/layouts.json';before=registry.read_bytes()
    out=tmp_path/'expanded';result=prepare(ROOT/'configs/environment_combinations/tabletop_v1.yaml',out)
    assert len(list((out/'scene_specs').glob('*.json')))==60
    assert result['summary']['registered'] is False and registry.read_bytes()==before
    with pytest.raises(FileExistsError):prepare(ROOT/'configs/environment_combinations/tabletop_v1.yaml',out)

def test_test_split_and_duplicate_axis_rejected():
    data=recipe();data['initial_states']['collection_splits'].append('test')
    with pytest.raises(ValueError):expand(data)
    data=recipe();data['object_counts'].append(3)
    with pytest.raises(ValueError,match='Duplicate'):expand(data)
