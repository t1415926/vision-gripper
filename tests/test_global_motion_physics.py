"""Opt-in multi-lap contact transport and deterministic replanning in real MuJoCo."""
import json,os,math
from pathlib import Path
import numpy as np
import pytest
pytestmark=pytest.mark.skipif(os.environ.get('VISION_ARM_MOTION_PHYSICS')!='1',reason='Requires isolated physical simulation')

def test_two_laps_replan_reset_mask_and_detachment():
    from vision_arm.validation.backends import GraspBackend
    from vision_arm.validation.runner import new_run,save_json
    root=Path(__file__).resolve().parents[1]
    catalog=json.loads((root/'configs/validation/catalog.json').read_text())
    scene=dict(catalog['scenes']['combo_v2_color_primitives_blue_n3']['config'])
    scene.update(target='box_orange',initial_state=9,image_size=64,max_steps=1600,motion=dict(enabled=True,type='global_loop',loop_radius_m=.15,speed_mps=.05))
    folder=new_run(root/'outputs/global-motion-physics-tests');print('Global physics output:',folder,flush=True)
    b=GraspBackend({'scene':scene},folder)
    try:
        b.reset(folder);b.evaluate();driver=b.scene.sim.motion_driver
        first=driver.path_info
        assert first['resolved_config']['direction_xy']!=(1.,0.)
        assert driver.geom not in b.scene.target.geom_ids
        trace=[]
        duration=driver.profile.preview_duration()+2*math.pi*.15/.05
        for i in range(math.ceil(duration*20)):
            b.step([0,0,0,0,0,0,-1]);ev=b.evaluate();trace.append(driver.get_state())
            assert not ev['custom_success'] and ev['hold_count']==0
            if i%20==0:assert b.independent_mask_audit()['equal']
        target=np.array([x['target_position'] for x in trace]);carrier=np.array([x['platform_position'] for x in trace])
        assert (np.ptp(target[:,:2],axis=0)>.295).all()
        assert np.max(np.linalg.norm(target[:,:2]-carrier[:,:2],axis=1))<.005
        assert np.ptp(target[:,2])<.003
        # Test-only external force demonstrates unconstrained detachment.
        d=driver.sim.data;m=driver.sim.model
        start=driver.get_state();d.xfrc_applied[driver.target_body,2]=float(m.body_mass[driver.target_body])*20
        for _ in range(5):b.step([0,0,0,0,0,0,-1]);ev=b.evaluate()
        d.xfrc_applied[driver.target_body]=0
        end=driver.get_state()
        assert end['target_position'][2]-start['target_position'][2]>.15
        assert not ev['custom_success'] and not ev['target_contact']
        driver.record=None
        b.scene.reset()
        assert driver.path_info==first
        assert driver.get_state()['motion_time']==0
        save_json(folder/'contract.json',dict(path=first,simulated_duration_s=duration,target_span_xy_m=np.ptp(target[:,:2],axis=0),
            max_slip_xy_m=float(np.max(np.linalg.norm(target[:,:2]-carrier[:,:2],axis=1))),detachment_lift_m=end['target_position'][2]-start['target_position'][2],
            reset_path_identical=True,intervention='Test-only external upward force; never policy evidence'))
    finally:b.close()
