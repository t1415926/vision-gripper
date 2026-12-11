"""Collection admission and resource scheduling contracts."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pytest

from vision_arm.data_generation.suspension import SuspensionConfig
from vision_arm.data_generation.suspended_visibility import VisibilityPolicy, VisibilityAudit, measure


def observation(step, mask):
    return NS(step_index=step, sim_time=step*.05, wrist=NS(mask=mask, mask_valid=True))


def test_whole_episode_rejects_occlusion_after_grasp():
    mask = np.zeros((32,32), np.uint8)
    mask[4:12,4:12] = 1
    audit = VisibilityAudit(VisibilityPolicy())
    audit.update(observation(0, mask), False)
    audit.update(observation(1, mask), True)
    audit.update(observation(2, np.zeros_like(mask)), True)
    report = audit.report()
    assert not report['passed'] and report['first_failure']['step'] == 2
    assert report['required_count'] == 3 and report['first_grasp_step'] == 1
    # Alternate scope must be explicit; it is never the collection default.
    before = VisibilityAudit(VisibilityPolicy(scope='before_grasp'))
    before.update(observation(0, mask), False)
    before.update(observation(1, np.zeros_like(mask)), True)
    assert before.report()['passed']


@pytest.mark.parametrize('case,reason', [('empty','small_or_empty_mask'),
    ('edge','mask_at_image_edge'), ('invalid','invalid_mask'), ('unavailable','invalid_mask')])
def test_rejects_unusable_real_masks(case, reason):
    mask = np.zeros((32,32), np.uint8)
    if case == 'edge': mask[:8,:8] = 1
    if case == 'invalid': mask = np.ones((32,32), np.float32)
    result = measure(mask, case != 'unavailable', VisibilityPolicy())
    assert not result['passed'] and result['reason'] == reason


@pytest.mark.parametrize('change', [{'target_asset':'cylinder','target_size':[.02]*3},
    {'target_size':[.01]*3}, {'target_rgba':[1,0,0,.5]},
    {'background_style':'missing'}, {'start_at_approach':1}])
def test_rejects_unverified_assets(change):
    with pytest.raises(ValueError): SuspensionConfig(**change)


def test_asset_backward_compatibility():
    box = SuspensionConfig()
    cyl = SuspensionConfig(target_asset='cylinder')
    assert box.target_size == (.02,.02,.02)
    assert cyl.target_size == (.02,.02)
    assert SuspensionConfig.parse(box.to_dict()) == box


def test_plan_repeats_are_deterministic_grouped_and_tamper_protected(tmp_path, monkeypatch):
    import vision_arm.data_generation.suspended_dataset as data
    # Redirect the test plan below /aidata/Dts without touching actual source files.
    import tempfile
    base = Path(tempfile.mkdtemp(prefix='suspended-plan-test-', dir='/aidata/Dts/vison-arm/outputs'))
    try:
        spec = data.read('configs/data_generation/suspended_collection_smoke.json')
        spec['repeats'] = 2
        monkeypatch.setattr(data, 'sources', lambda: {})
        data.make_plan(spec, base/'a')
        data.make_plan(spec, base/'b')
        a, b = data.verify(base/'a'), data.verify(base/'b')
        assert a['attempts'] == b['attempts']
        groups = {}
        for row in a['attempts']:
            groups.setdefault(row['group'], set()).add(row['split'])
        assert len(a['attempts']) == 48 and all(len(s) == 1 for s in groups.values())
        (base/'a'/'plan.json').write_text('{}')
        with pytest.raises(ValueError, match='Plan hash changed'): data.verify(base/'a')
    finally:
        import shutil
        shutil.rmtree(base)


def test_slots_stop_and_worker_environment():
    from scripts.collect_suspended_dataset import worker_env
    from scripts.collect_dynamic_dataset_parallel import dispatch
    from threading import Lock
    import time
    env = worker_env(3, 2)
    assert env['MUJOCO_EGL_DEVICE_ID'] == env['CUDA_VISIBLE_DEVICES'] == '3'
    assert env['OMP_NUM_THREADS'] == env['OPENBLAS_NUM_THREADS'] == '2'
    live, peak, lock = set(), [], Lock()
    def execute(slot, row):
        with lock:
            assert slot not in live
            live.add(slot)
            peak.append(len(live))
        time.sleep(.02)
        with lock: live.remove(slot)
        return row
    done = []
    dispatch(list(range(6)), [(2,0),(3,0)], execute, lambda slot,row: done.append(row),
             lambda: False, lambda slot: True, lambda slot,row: None)
    assert sorted(done) == list(range(6)) and max(peak) == 2
    dispatch([1], [(2,0)], execute, lambda *_: pytest.fail('STOP dispatched work'),
             lambda: True, lambda slot: True, lambda *_: None)


def test_resume_reaudits_archive_not_stale_success_marker(tmp_path):
    from scripts.collect_suspended_dataset import recover
    (tmp_path/'result.json').write_text(json.dumps({'path':None,'custom_success':True}))
    (tmp_path/'suspended-audit.json').write_text(json.dumps({'passed':True}))
    audit, _ = recover(tmp_path, VisibilityPolicy().to_dict(), False)
    assert audit == {'passed':False,'reason':'no_published_episode'}


def test_visibility_rejection_preserves_existing_hdf5_contract():
    from test_data_generation_contract import episode
    from vision_arm.datasets.schema import validate_episode, MaskStatus
    data, meta = episode()
    data['observations/mask'][-1] = 0
    data['observations/mask_status'][-1] = MaskStatus.NOT_VISIBLE
    meta['termination_reason'] = 'visibility_rejected'
    assert validate_episode(data, meta) == 3
    assert not meta['custom_success']
    # Diagnostic visibility policy belongs in a hashed sidecar, not policy metadata.
    meta['visibility_audit'] = {}
    with pytest.raises(ValueError, match='metadata fields'):
        validate_episode(data, meta)


def test_bounded_retry_preserves_incomplete_attempt(tmp_path, monkeypatch):
    import scripts.collect_suspended_dataset as cli
    for name in ('attempts','logs'): (tmp_path/name).mkdir()
    first=tmp_path/'attempts'/'000000-r00'
    first.mkdir()
    marker=first/'partial-evidence'
    marker.write_text('preserve')
    launched=[]
    def fake_run(command, **kwargs):
        retry=int(command[command.index('--attempt')+1])
        launched.append(retry)
        folder=tmp_path/'attempts'/f'000000-r{retry:02d}'
        folder.mkdir()
        (folder/'result.json').write_text(json.dumps({'path':None,'custom_success':False}))
    monkeypatch.setattr(cli.subprocess,'run',fake_run)
    options=NS(max_attempts=2,qualify=False,cpu_threads=2,timeout=30,
               policy=VisibilityPolicy().to_dict())
    state=cli.execute(tmp_path,(2,0),{'id':'000000'},options)
    assert launched == [1] and len(state['attempt_history']) == 2
    assert state['status'] == 'failure' and marker.read_text() == 'preserve'
    (tmp_path/'STOP').touch()
    state=cli.execute(tmp_path,(2,0),{'id':'000000'},options)
    assert len(state['attempt_history']) == 1 and marker.read_text() == 'preserve'


def test_qualification_never_truncates_long_reference_path(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from vision_arm.data_generation.config import load_config
    from vision_arm.data_generation.suspended_dataset import qualify
    scene=NS(reset=lambda: NS(sim_time=0.),
             sim=NS(motion_driver=NS(path_info={'preview_duration_s':121.})))
    monkeypatch.setattr('vision_arm.data_generation.scene.GraspScene',lambda _:nullcontext(scene))
    config=replace(load_config('configs/data_generation/suspended_target_grasp.yaml'),max_steps=2420)
    with pytest.raises(ValueError,match='Full reference path exceeds'):
        qualify(config.to_dict(),VisibilityPolicy().to_dict(),tmp_path/'qualification')
