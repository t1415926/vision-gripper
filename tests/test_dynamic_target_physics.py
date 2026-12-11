"""Opt-in real MuJoCo contract probe; external force is a labelled test intervention."""
import json
import os
from pathlib import Path
import numpy as np
import pytest

pytestmark=pytest.mark.skipif(os.environ.get('VISION_ARM_MOTION_PHYSICS')!='1',reason='Requires isolated GPU simulation')

def test_contact_transport_mask_reset_and_physical_detachment():
    from vision_arm.validation.backends import GraspBackend
    from vision_arm.validation.runner import save_json, new_run
    from vision_arm.data_generation.motion_driver import PLATFORM
    root=Path(__file__).resolve().parents[1]
    catalog=json.loads((root/'configs/validation/catalog.json').read_text())
    scene=dict(catalog['scenes']['combo_v2_color_primitives_base_n3']['config'])
    scene.update(initial_state=9,image_size=64,max_steps=1000,motion=dict(enabled=True,type='linear_pingpong'))
    c={'scene':scene}
    folder=new_run(root/'outputs/motion-physics-tests')
    print('Physical contract output:',folder,flush=True)
    backend=GraspBackend(c,folder)
    try:
        backend.reset(folder)
        driver=backend.scene.sim.motion_driver;m=driver.sim.model;d=driver.sim.data
        assert PLATFORM not in backend.scene.sim._env.env.objects_dict
        assert driver.geom not in backend.scene.target.geom_ids
        assert backend.independent_mask_audit()['equal']
        origin=driver.get_state()['target_position']
        ev=backend.evaluate(); assert ev['z_ref'] is not None
        trace=[]
        for i in range(300):
            backend.step([0,0,0,0,0,0,-1]);ev=backend.evaluate();state=driver.get_state();trace.append(state)
            assert not ev['custom_success'] and ev['hold_count']==0
            assert abs(ev['target_dz'])<.002
            if i%20==0:assert backend.independent_mask_audit()['equal']
        target=np.array([x['target_position'] for x in trace]);carrier=np.array([x['platform_position'] for x in trace])
        assert np.ptp(target[:,0])>.055
        assert np.max(np.linalg.norm(target[:,:2]-carrier[:,:2],axis=1))<.005
        reference=np.array([x['reference_position'] for x in trace])
        assert np.max(np.linalg.norm(reference-carrier,axis=1))<.001
        # Lift by externally applied force, never by qpos writes. This is NOT policy evidence.
        before=driver.get_state()
        d.xfrc_applied[driver.target_body,2]=float(m.body_mass[driver.target_body])*20
        for _ in range(5):backend.step([0,0,0,0,0,0,-1]);ev=backend.evaluate()
        d.xfrc_applied[driver.target_body]=0
        after=driver.get_state()
        assert after['target_position'][2]-before['target_position'][2]>.15
        assert not ev['custom_success'] and not ev['target_contact']
        assert backend.independent_mask_audit()['equal']
        for _ in range(3):backend.step([0,0,0,0,0,0,-1]);backend.evaluate()
        assert abs(driver.get_state()['platform_position'][0]-after['platform_position'][0])>.0005
        save_json(folder/'contract.json',dict(transport_peak_to_peak_m=float(np.ptp(target[:,0])),max_reference_error_m=float(np.max(np.linalg.norm(reference-carrier,axis=1))),
            max_slip_xy_m=float(np.max(np.linalg.norm(target[:,:2]-carrier[:,:2],axis=1))),detach_before=before,detach_after=after,
            intervention='External upward body force for 0.25 simulated seconds; no policy or qpos intervention'))
        driver.record=None
        backend.scene.reset()
        reset=driver.get_state()
        np.testing.assert_allclose(reset['reference_position'],driver.origin)
        assert reset['motion_time']==0 and reset['phase']=='delay'
    finally:backend.close()
