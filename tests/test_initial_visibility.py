from types import SimpleNamespace
import numpy as np
import h5py
import pytest
from vision_arm.data_generation import visibility as v


def views(a=1, b=1):
    return {name: (np.full((4,4,1), n, dtype=np.uint8), True)
            for name,n in zip(v.CAMERAS,(a,b))}


@pytest.mark.parametrize('a,b,passed', [(1,1,True),(0,1,False),(1,0,False),(0,0,False)])
def test_both_views_required(a,b,passed):
    assert v.check_masks(views(a,b))['pass'] is passed


def test_missing_or_invalid_not_visible():
    data=views();data.pop(v.CAMERAS[1]);assert not v.check_masks(data)['pass']
    data=views();data[v.CAMERAS[1]]=(np.ones((4,4)),False)
    assert not v.check_masks(data)['pass']


def test_pixel_threshold():
    data=views();policy={**v.load_policy(),'minimum_visible_pixels':17}
    assert not v.check_masks(data,policy)['pass']
    policy['minimum_visible_pixels']=16;assert v.check_masks(data,policy)['pass']


def test_file_checks_first_frame_not_later_recovery(tmp_path):
    path=tmp_path/'episode.h5'
    with h5py.File(path,'w') as f:
        for prefix in ('','wrist_'):
            mask=np.ones((2,4,4,1),dtype=np.uint8)
            if prefix:mask[0]=0
            f['observations/'+prefix+'mask']=mask
            f['observations/'+prefix+'mask_valid']=[True,True]
    with pytest.raises(ValueError,match='initial_target_not_visible'):
        v.require_visible(v.check_file(path))


def test_collector_rejects_before_expert_or_action(tmp_path,monkeypatch):
    import vision_arm.data_generation.collector as c
    from vision_arm.data_generation.config import load_config
    from dataclasses import replace
    cfg=load_config(c.ROOT/'configs/data_generation/cube_pair_wide.yaml')
    obs=SimpleNamespace(camera='agentview',mask=np.ones((4,4)),mask_valid=True,
        wrist=SimpleNamespace(mask=np.zeros((4,4)),mask_valid=True))
    class Scene:
        def __init__(self,*a,**k):pass
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def reset(self):return obs
    monkeypatch.setattr(c,'GraspScene',Scene)
    monkeypatch.setattr(c,'ROOT',tmp_path)
    monkeypatch.setattr(c,'create',lambda *a,**k: pytest.fail('expert must not be constructed'))
    # Collector deliberately restricts outputs to /aidata/Dts.
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory(dir='/aidata/Dts') as directory:
        out=Path(directory)/'rejected'
        result=c.collect_episode(cfg,out)
        assert result['transitions']==0 and result['path'] is None
        assert result['termination_reason']=='initial_target_not_visible'
        assert (out/'initial-visibility.json').exists()
        assert not (out/'episodes').exists()
