"""Full rotation grasp frames and independent reset IK. Never moves a target."""
import numpy as np
from scipy.spatial.transform import Rotation

def grasp_frame(spatial, geometry, rotation):
    # Body local Y closes the jaws. Body local Z points into the object.
    dims=np.asarray(geometry.dimensions_m)
    axis=spatial.closing_axis
    if spatial.family=='geometry':
        axis=int(np.argmin(dims)) if geometry.kind=='box' else 1
    closing=rotation[:,axis].copy()
    angle=np.deg2rad(spatial.approach_angle_deg)
    az=np.deg2rad(spatial.approach_azimuth_deg)
    inward=np.array([np.sin(angle)*np.cos(az),np.sin(angle)*np.sin(az),-np.cos(angle)])
    if spatial.family=='geometry':
        # Geometry family follows the object's full 3D frame, not just its yaw.
        other=[i for i in (2,0,1) if i!=axis]
        inward=-rotation[:,other[0]]
        if geometry.kind=='cylinder':
            closing=rotation[:,1];inward=-rotation[:,2]
    # Symmetric parallel jaws choose the camera-facing branch.
    if closing[1]>0:closing=-closing
    inward/=np.linalg.norm(inward)
    closing-=inward*np.dot(closing,inward)
    if np.linalg.norm(closing)<.2: raise ValueError('Degenerate approach/closing axes')
    closing/=np.linalg.norm(closing)
    x=np.cross(closing,inward);x/=np.linalg.norm(x)
    closing=np.cross(inward,x)
    return np.column_stack([x,closing,inward])

def solve_ik(env, center, desired, *, seed=None):
    import mujoco
    m=env.sim.model;d=env.sim.data;raw=m._model
    ik=mujoco.MjData(raw);ik.qpos[:]=d.qpos
    r=env.robots[0];joints=np.asarray(r._ref_joint_pos_indexes);dofs=np.asarray(r._ref_joint_vel_indexes)
    if seed is not None:ik.qpos[joints]=seed
    g=r.gripper['right'];site=m.site_name2id(g.important_sites['grip_site'])
    pads=[m.geom_name2id(g.important_geoms[k][-1]) for k in ('left_fingerpad','right_fingerpad')]
    offset=d.site_xmat[site].reshape(3,3).T@(d.geom_xpos[pads].mean(axis=0)-d.site_xpos[site])
    eef=m.body_name2id(r.robot_model.eef_name['right'])
    control_offset=d.body_xmat[eef].reshape(3,3).T@d.site_xmat[site].reshape(3,3)
    desired_site=desired@control_offset
    target=np.asarray(center)-desired_site@offset
    jp=np.zeros((3,raw.nv));jr=np.zeros((3,raw.nv))
    for _ in range(350):
        mujoco.mj_forward(raw,ik)
        err=np.r_[target-ik.site_xpos[site],.25*Rotation.from_matrix(desired_site@ik.site_xmat[site].reshape(3,3).T).as_rotvec()]
        if np.linalg.norm(err[:3])<.004 and np.linalg.norm(err[3:])<.015:
            return ik.qpos[joints].copy()
        mujoco.mj_jacSite(raw,ik,jp,jr,site)
        j=np.vstack([jp[:,dofs],.25*jr[:,dofs]])
        dq=j.T@np.linalg.solve(j@j.T+.001*np.eye(6),err)
        ik.qpos[joints]+=np.clip(dq,-.1,.1)
        for i,jid in enumerate(r._ref_joint_indexes):
            if raw.jnt_limited[jid]:
                lo,hi=raw.jnt_range[jid];ik.qpos[joints[i]]=np.clip(ik.qpos[joints[i]],lo+.01,hi-.01)
    raise ValueError('spatial_pose_ik_failed: '+str(np.asarray(center).tolist())+' residual '+str(err.tolist()))

def initialize_robot(env,config):
    s=config.spatial;r=env.robots[0];d=env.sim.data
    ctrl=r.part_controllers['right']
    # These two quantities depend ONLY on the independent robot stream.
    position=ctrl.origin_pos+ctrl.origin_ori@np.asarray(s.robot_position)
    desired=ctrl.origin_ori@Rotation.from_euler('xyz',s.robot_euler_deg,degrees=True).as_matrix()@np.diag([1.,-1.,-1.])
    q=solve_ik(env,position,desired)
    r.set_robot_joint_positions(q);d.qvel[r._ref_joint_vel_indexes]=0
    for index in r._ref_gripper_joint_pos_indexes['right']:d.qpos[index]=.04
    d.qvel[r._ref_gripper_joint_vel_indexes['right']]=0
    env.sim.forward()
    for controller in r.part_controllers.values():controller.update(force=True);controller.reset_goal()
    return dict(robot_seed=s.robot_seed,object_seed=s.object_seed,robot_position=list(s.robot_position),
                robot_euler_deg=list(s.robot_euler_deg),robot_joint_positions=q.tolist(),
                independence='Robot reset solver reads only robot configuration, never target pose')

def validate_spatial_path(driver):
    c=driver.config;s=driver.spatial;m=driver.sim.model;d=driver.sim.data
    low,high=driver.profile.bounds()
    radius=max(float(m.geom_rbound[g])+np.linalg.norm(d.geom_xpos[g]-d.body_xpos[driver.body])
               for g in range(m.ngeom) if m.geom_bodyid[g]==driver.body and (m.geom_contype[g] or m.geom_conaffinity[g]))
    margin=radius+c.safety_margin_m
    if np.any(low-margin<np.asarray(c.workspace_lower)) or np.any(high+margin>np.asarray(c.workspace_upper)):
        raise ValueError('spatial_sweep_outside_workspace')
    for i in range(d.ncon):
        contact=d.contact[i]
        if contact.dist<-.0001 and driver.body in (m.geom_bodyid[contact.geom1],m.geom_bodyid[contact.geom2]):
            raise ValueError('spatial_initial_target_penetration')
    checks=[];duration=max(5.,driver.profile.preview_duration())
    from .experts.geometry import select_geometry
    geometry=select_geometry({'asset':c.target_asset,'size':c.target_size})
    body=grasp_frame(s,geometry,driver.origin_rotation)
    points=[driver.base_position+driver.base_rotation@driver.profile.sample(float(t)).position for t in np.linspace(0,duration,9)]
    # Pose reachability is checked without moving the actual robot.
    if driver.target=='cube_1':
        for p in points:
            for distance in (0.,.10):
                q=solve_ik(driver.env,p-body[:,2]*distance,body)
                checks.append(dict(position=p.tolist(),approach_m=distance,joint_positions=q.tolist()))
    return dict(type=c.motion_type,resolved_config=c.to_dict(),bounds=[low.tolist(),high.tolist()],
                reference_samples=[p.tolist() for p in points],ik_checks=checks,preview_duration_s=duration,
                target_collision_radius_m=radius,clearance_m=margin,
                spatial_initialization=driver.env.spatial_initialization,
                ik_notice='Discrete full 6D pose reachability; actual collision and visibility monitored each step')
