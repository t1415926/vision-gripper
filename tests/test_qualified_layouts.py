from copy import deepcopy
import pytest
from scripts.finalize_visible_layouts import build
from vision_arm.data_generation.visibility import load_policy


def fixture():
    import json
    from pathlib import Path
    source=json.loads(Path('outputs/environment-candidates-v2-20261029/manifest.json').read_text())
    source['scenes']=source['scenes'][:1]
    entry=source['scenes'][0];spec=entry['spec']
    good={'policy':load_policy(),'pass':True,'cameras':{c:{'mask_valid':True,'visible_pixels':100,'pass':True} for c in load_policy()['required_cameras']}}
    rows=[{'initial_state':i,'seed':spec['initial_seeds'][i],'passed':True,
           'targets':{t:deepcopy(good) for t in entry['expert_bindings']}}
          for i in spec['splits']['debug']+spec['splits']['train']]
    report={'complete':True,'rows':rows,'ab_reset':[{'state_sha256':'same','visibility':good} for _ in range(2)]}
    return source,{spec['scene_id']:report}


def test_reindex_preserves_seed_split_geometry():
    s,reports=fixture();old=s['scenes'][0]['spec'];r=reports[old['scene_id']]
    # Reject one training state, keep train/debug and frozen splits separate.
    row=r['rows'][4];row.update(passed=False,error='invisible');row.pop('targets')
    result=build(s,reports);new=result['scenes'][0]['spec']
    assert len(new['splits']['train'])==47
    assert new['objects']==old['objects']
    assert new['initial_seeds'][4]==old['initial_seeds'][5]
    assert [new['initial_seeds'][i] for i in new['splits']['test']]==[old['initial_seeds'][i] for i in old['splits']['test']]
    assert result['summary']['excluded_debug_train_states']==1


@pytest.mark.parametrize('change',['seed','incomplete','missing_target','zero_pixels','ab_mismatch'])
def test_unverified_or_tampered_results_rejected(change):
    s,reports=fixture();r=next(iter(reports.values()))
    if change=='seed':r['rows'][0]['seed']+=1
    if change=='incomplete':r['rows'].pop()
    if change=='missing_target':r['rows'][0]['targets'].pop(next(iter(r['rows'][0]['targets'])))
    if change=='zero_pixels':next(iter(r['rows'][0]['targets'].values()))['cameras']['robot0_eye_in_hand']['visible_pixels']=0
    if change=='ab_mismatch':r['ab_reset'][1]['state_sha256']='different'
    with pytest.raises(ValueError):build(s,reports)
