"""Render and independently audit masks; diagnostic interventions are NOT demonstrations."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import cv2
import numpy as np
from vision_arm import Action
from vision_arm.data_generation.config import load_config
from vision_arm.data_generation.scene import GraspScene
from vision_arm.data_generation.target_mask import TargetMappingError
from vision_arm.datasets.schema import MaskStatus


def audit_frame(scene, frame):
    """Independent MuJoCo geom segmentation + direct RGB at unchanged current state."""
    import mujoco
    sim = scene.sim._env.sim
    h,w = frame.rgb.shape[:2]
    before = sim.get_state().flatten().copy()
    rgb = sim.render(camera_name=frame.camera, width=w, height=h)[::-1]
    seg = sim.render(camera_name=frame.camera, width=w, height=h, segmentation=True)[::-1]
    expected = ((seg[...,0] == int(mujoco.mjtObj.mjOBJ_GEOM))
                & np.isin(seg[...,1], scene.target.visual_geom_ids))
    rgb_error = int(np.count_nonzero(frame.rgb != rgb))
    mask_error = int(np.count_nonzero(frame.mask != expected))
    rgb_max = int(np.abs(frame.rgb.astype(np.int16)-rgb.astype(np.int16)).max())
    # Repeated GPU rasterization can differ by one intensity level at a few pixels.
    # Never permit a mask disagreement or a visible RGB displacement.
    if rgb_max > 1 or rgb_error > 32 or mask_error:
        raise AssertionError(f'Current-state mismatch: RGB={rgb_error}, max={rgb_max}, mask={mask_error}')
    np.testing.assert_array_equal(before, sim.get_state().flatten())
    robot = scene.sim._env.env.robots[0]
    np.testing.assert_allclose(frame.proprioception['joint_pos'],
        sim.data.qpos[robot._ref_joint_pos_indexes], atol=1e-6, rtol=0)
    points = np.argwhere(frame.mask)
    return {'step':frame.step_index, 'sim_time':frame.sim_time, 'target':frame.target_identity,
            'mask_pixels':int(frame.mask.sum()), 'mask_status':int(frame.mask_status),
            'rgb_mismatched_values':rgb_error, 'rgb_max_abs_difference':rgb_max, 'mask_mismatched_pixels':mask_error,
            'centroid_yx':points.mean(axis=0).tolist() if len(points) else None}


def overlay(frame, label=''):
    rgb = frame.rgb.copy()
    hit = frame.mask.astype(bool)
    rgb[hit] = (.55*rgb[hit] + .45*np.array([30,255,70])).astype(np.uint8)
    contours,_ = cv2.findContours(frame.mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(rgb, contours, -1, (255,60,40), 1)
    cv2.putText(rgb, label or frame.target_identity, (6,16), cv2.FONT_HERSHEY_SIMPLEX, .35, (255,255,255),1)
    return rgb


def save_rgb(path, rgb):
    if not cv2.imwrite(str(path), rgb[...,::-1]):
        raise RuntimeError(f'Image write failed: {path}')


def validate(output, config):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows=[]; video_frames=[]; identities=[]
    with GraspScene(config) as scene:
        first=scene.reset(); old=scene._resolver
        body_pos=scene.sim._env.sim.model.body_pos.copy()
        qpos=scene.sim._env.sim.data.qpos.copy()
        identities.append(asdict(scene.target))
        rows.append({'case':'static_target_1', **audit_frame(scene, first)})
        save_rgb(output/'target-1.png',overlay(first))
        second=scene.reset(target='akita_black_bowl_2')
        identities.append(asdict(scene.target))
        rows.append({'case':'static_target_2', **audit_frame(scene, second)})
        np.testing.assert_array_equal(body_pos,scene.sim._env.sim.model.body_pos)
        np.testing.assert_array_equal(qpos,scene.sim._env.sim.data.qpos)
        np.testing.assert_allclose(first.rgb.astype(np.int16),second.rgb.astype(np.int16),atol=1,rtol=0)
        assert np.count_nonzero(first.rgb!=second.rgb)<=32
        assert first.mask.any() and second.mask.any() and not np.logical_and(first.mask,second.mask).any()
        try:old.assert_current(scene.sim._env.env,scene.sim.generation)
        except TargetMappingError:pass
        else:raise AssertionError('Stale mapping was accepted')
        save_rgb(output/'target-2.png',overlay(second))
        save_rgb(output/'target-comparison.png',np.concatenate([overlay(first),overlay(second)],axis=1))
        frame=scene.reset(target='akita_black_bowl_1')
        for i in range(60):
            action=Action.delta(dz=.08 if i<20 else 0, dx=.08 if 20<=i<40 else -.08 if i>=40 else 0,gripper=-1)
            frame=scene.step(action).observation
            rows.append({'case':'robot_motion',**audit_frame(scene,frame)})
            video_frames.append(overlay(frame,'robot motion / bowl_1'))
        save_rgb(output/'robot-motion.png',overlay(frame))
        frame=scene.reset()
        env=scene.sim._env.env
        joint=env.objects_dict[scene.target.name].joints[0]
        q0=env.sim.data.get_joint_qpos(joint).copy()
        for i in range(50):
            # Explicit diagnostic state intervention, not an expert action.
            q=q0.copy();q[0]+=.12*np.sin(2*np.pi*i/49);q[2]+=.10
            env.sim.data.set_joint_qpos(joint,q)
            env.sim.data.set_joint_qvel(joint,np.zeros(6))
            result=scene.sim.step(Action.open_gripper())
            frame=scene._frame(result.observation)
            rows.append({'case':'controlled_target_motion_NOT_demo',**audit_frame(scene,frame)})
            video_frames.append(overlay(frame,'target pose intervention / NOT demo'))
            if i in (12,36):save_rgb(output/f'moving-target-{i}.png',overlay(frame))
        # Known identity outside the view must remain valid, with an empty visible mask.
        q=q0.copy();q[0]=10.;env.sim.data.set_joint_qpos(joint,q)
        env.sim.data.set_joint_qvel(joint,np.zeros(6))
        result=scene.sim.step(Action.open_gripper());frame=scene._frame(result.observation)
        rows.append({'case':'out_of_view_NOT_demo',**audit_frame(scene,frame)})
        assert frame.mask_valid and frame.mask_status==MaskStatus.NOT_VISIBLE and not frame.mask.any()
        save_rgb(output/'not-visible.png',overlay(frame,'known target outside view'))
        video_frames.extend([overlay(frame,'known target outside view')]*10)
    writer=cv2.VideoWriter(str(output/'mask-alignment.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),20,(config.image_size,config.image_size))
    if not writer.isOpened():raise RuntimeError('Video writer unavailable')
    try:
        for rgb in video_frames:writer.write(rgb[...,::-1])
    finally:writer.release()
    reader=cv2.VideoCapture(str(output/'mask-alignment.mp4'));decoded=0
    try:
        while True:
            ok,frame=reader.read()
            if not ok:break
            assert frame.shape==(config.image_size,config.image_size,3);decoded+=1
    finally:reader.release()
    assert decoded==len(video_frames)
    moving=[r['centroid_yx'] for r in rows if r['case']=='controlled_target_motion_NOT_demo' and r['centroid_yx']]
    span=np.ptp(moving,axis=0).tolist()
    assert max(span)>10,span
    report={'config':config.to_dict(),'segmentation':'robosuite 1.5.2 instance observations',
        'oracle':'MuJoCo geom segmentation using dynamically resolved visual geoms',
        'identities':identities,'rows':rows,'all_mask_checks_exact':True, 'rgb_tolerance':{'max_intensity_difference':1,'max_differing_channel_values':32},'video_frames':decoded,
        'video_fps':20,'target_centroid_span_yx_px':span,'stale_mapping_rejected':True,
        'target_switch_same_state_disjoint_masks':True,
        'target_switch_rgb_exact':bool(np.array_equal(first.rgb,second.rgb)),
        'warning':'Diagnostic state interventions and repeated end frames: not a training trajectory or grasp demonstration.'}
    (output/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ('rows','identities','config')},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/data_generation/grasp_baseline.yaml')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    validate(args.output,load_config(args.config))
