"""Conservative complete-geometry clearance plus discrete Panda pose IK.

Finite samples are evidence of reachable poses, NOT a continuous motion planner.
No target or actual robot state is changed: IK uses an independent MjData.
"""
import numpy as np
from scipy.spatial.transform import Rotation

def validate_path(driver):
    import mujoco
    c=driver.config;m=driver.sim.model;d=driver.sim.data
    low,high=driver.profile.bounds()
    radius=max(float(m.geom_rbound[g]) + np.linalg.norm(d.geom_xpos[g]-d.body_xpos[driver.body])
               for g in range(m.ngeom) if m.geom_bodyid[g]==driver.body and (m.geom_contype[g] or m.geom_conaffinity[g]))
    margin=radius+c.safety_margin_m
    if np.any(low-margin<np.array(c.workspace_lower)) or np.any(high+margin>np.array(c.workspace_upper)):
        raise ValueError('Complete reference sweep plus target radius and margin exceeds workspace')
    raw=m._model;ik=mujoco.MjData(raw);ik.qpos[:]=d.qpos
    r=driver.env.robots[0];joints=np.array(r._ref_joint_pos_indexes);dofs=np.array(r._ref_joint_vel_indexes)
    gripper=r.gripper['right'];site=m.site_name2id(gripper.important_sites['grip_site'])
    pads=[m.geom_name2id(gripper.important_geoms[k][-1]) for k in ('left_fingerpad','right_fingerpad')]
    offset=d.site_xmat[site].reshape(3,3).T@(d.geom_xpos[pads].mean(axis=0)-d.site_xpos[site])
    desired=np.diag([1.,-1.,-1.])
    from .experts.geometry import grasp_pose,select_geometry
    profile={'asset':c.target_asset,'size':c.target_size}
    geometry=select_geometry(profile)
    # Control grip-site rotation offset is measured using actual robot eef body pose.
    eef_body=r.robot_model.eef_name['right']
    eb=m.body_name2id(eef_body)
    control_offset=d.body_xmat[eb].reshape(3,3).T@d.site_xmat[site].reshape(3,3)
    rotation=driver.origin_rotation
    _,body=grasp_pose(geometry,driver.origin,rotation);desired=body@control_offset
    duration=max(5.,getattr(driver.profile,'preview_duration',lambda:10.)())
    times=np.linspace(0,duration,33)
    points=[driver.base_position+driver.base_rotation@driver.profile.sample(float(t)).position for t in times]
    fixed=[]
    robot_geoms=[]
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_bodyid[g]==driver.body:continue
        b=int(m.geom_bodyid[g]);movable=False;is_robot=False
        while b>0:
            movable|=bool(m.body_jntnum[b]);is_robot|=(m.body_id2name(b) or '').startswith('robot0_')
            b=int(m.body_parentid[b])
        if not movable:
            extent=np.abs(d.geom_xmat[g].reshape(3,3))@m.geom_size[g] if m.geom_type[g]==6 else np.full(3,m.geom_rbound[g])
            if m.geom_type[g]==0:continue # infinite floor checked explicitly below
            fixed.append((g,d.geom_xpos[g]-extent,d.geom_xpos[g]+extent))
        if is_robot:robot_geoms.append(g)
    world_low=driver.base_position+driver.base_rotation@low
    world_high=driver.base_position+driver.base_rotation@high
    for _,obstacle_low,obstacle_high in fixed:
        if np.all(world_high+margin+np.array([0.,0.,.09])>=obstacle_low) and np.all(world_low-margin<=obstacle_high):
            raise ValueError('Full reference/approach swept AABB intersects static geometry')
    jacp=np.zeros((3,raw.nv));jacr=np.zeros((3,raw.nv));checks=[]
    for point in points:
        for _,lo,hi in fixed:
            if np.all(point+margin>=lo) and np.all(point-margin<=hi):raise ValueError('Reference intersects static geometry clearance')
        for height in (0.,.09):
            target=point+np.array([0.,0.,height])-desired@offset
            ik.qpos[:]=d.qpos
            solved=False
            for iteration in range(180):
                mujoco.mj_forward(raw,ik)
                error=np.r_[target-ik.site_xpos[site], .25*Rotation.from_matrix(desired@ik.site_xmat[site].reshape(3,3).T).as_rotvec()]
                if np.linalg.norm(error[:3])<.006 and np.linalg.norm(error[3:])<.025:solved=True;break
                mujoco.mj_jacSite(raw,ik,jacp,jacr,site)
                jac=np.vstack([jacp[:,dofs],.25*jacr[:,dofs]])
                dq=jac.T@np.linalg.solve(jac@jac.T+.002*np.eye(6),error)
                ik.qpos[joints]+=np.clip(dq,-.12,.12)
                for index,j in enumerate(r._ref_joint_indexes):
                    if raw.jnt_limited[j]:ik.qpos[joints[index]]=np.clip(ik.qpos[joints[index]],*raw.jnt_range[j])
            if not solved:raise ValueError('Discrete pose/approach IK failed at '+str(point.tolist()))
            checks.append(dict(position=point.tolist(),approach_m=height,position_error_m=float(np.linalg.norm(error[:3])),joint_positions=ik.qpos[joints].tolist()))
    for i in range(d.ncon):
        co=d.contact[i]
        if driver.body in (m.geom_bodyid[co.geom1],m.geom_bodyid[co.geom2]) and co.dist<-.0001:raise ValueError('Initial target penetration: '+str((m.geom_id2name(co.geom1),m.geom_id2name(co.geom2),co.dist,driver.origin,driver.base_position)))
    return dict(type=c.motion_type,resolved_config=c.to_dict(),center=(driver.base_position+driver.base_rotation@getattr(driver.profile,'center',driver.profile.origin)).tolist(),
        bounds=[(driver.base_position+driver.base_rotation@x).tolist() for x in (low,high)],
        working_area_xy=[(driver.base_position+np.array(c.workspace_lower))[:2].tolist(),(driver.base_position+np.array(c.workspace_upper))[:2].tolist()],
        reference_samples=[p.tolist() for p in points],target_collision_radius_m=radius,clearance_m=margin,
        ik_checks=checks,ik_notice='Discrete pose/approach IK with joint limits; no continuous reachability guarantee',
        preview_duration_s=duration,reference_frame='robot_base; controller origin transform to world')
