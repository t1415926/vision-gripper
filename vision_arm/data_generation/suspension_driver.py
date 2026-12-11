"""World-frame bounded COM wrench at EVERY MuJoCo physical substep.

Three independent channels: gravity, translational tracking, rotational tracking.
Gravity has a separate finite limit, never clipped away by tracking saturation.
Maximum total linear norm <= max_gravity_force_n + max_tracking_force_n.
Only our last contribution is removed/replaced; other external wrenches survive.
"""
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation
from .motion_driver import MotionDriver
from .suspension import make_suspension_profile
from .interaction import InteractionController

def limit_norm(v,limit):
    v=np.asarray(v,float);return v*min(1.,limit/max(float(np.linalg.norm(v)),1e-15))

def contact_evidence(env,target_name,history=None):
    m=env.sim.model;d=env.sim.data;r=env.robots[0];g=r.gripper['right']
    obj=env.objects_dict[target_name];bid=m.body_name2id(obj.root_body)
    target={m.geom_name2id(n) for n in obj.contact_geoms}
    left={m.geom_name2id(n) for n in g.important_geoms['left_fingerpad']}
    right={m.geom_name2id(n) for n in g.important_geoms['right_fingerpad']}
    robot={i for i in range(m.ngeom) if (m.geom_id2name(i) or '').startswith(('robot0_','gripper0_'))}
    touched=set();robot_contact=False;unsafe=False;contacts=[]
    for i in range(d.ncon):
        c=d.contact[i];a,b=int(c.geom1),int(c.geom2)
        if a in target or b in target:
            other=b if a in target else a
            touched.add(other);robot_contact|=other in robot
            contacts.append(dict(other_geom=m.geom_id2name(other),distance_m=float(c.dist)))
            unsafe|=other not in robot and c.dist<-.0005
        if c.dist<-.004 and ((a in robot and b not in robot and b not in target) or (b in robot and a not in robot and a not in target)):
            unsafe=True
    site=m.site_name2id(g.important_sites['grip_site']);er=d.site_xmat[site].reshape(3,3)
    position=d.body_xpos[bid].copy();rotation=d.body_xmat[bid].reshape(3,3).copy()
    relative=er.T@(position-d.site_xpos[site]);relative_rotation=er.T@rotation
    velocity=d.get_body_xvelp(obj.root_body).copy()
    eef_velocity=d.get_site_xvelp(g.important_sites['grip_site']).copy()
    relative_speed=float(np.linalg.norm(velocity-eef_velocity))
    bilateral=bool(touched&left) and bool(touched&right)
    q=d.qpos[r._ref_gripper_joint_pos_indexes['right']]
    closed=bool(np.mean(np.abs(q))<.037)
    drift=angle=0.
    if history is not None:
        if bilateral and history.get('relative') is not None:
            drift=float(np.linalg.norm(relative-history['relative']))
            delta=relative_rotation@history['rotation'].T
            # Cylinder yaw is continuously symmetric; compare longitudinal axes.
            if history.get('symmetric',False):angle=float(np.arccos(np.clip(np.dot(relative_rotation[:,2],history['rotation'][:,2]),-1,1)))
            else:angle=float(np.linalg.norm(Rotation.from_matrix(delta).as_rotvec()))
        if bilateral and history.get('relative') is None:
            history.update(relative=relative.copy(),rotation=relative_rotation.copy())
        elif not bilateral:history.update(relative=None,rotation=None)
    return dict(contacts=contacts,bilateral=bilateral,left=bool(touched&left),right=bool(touched&right),closed=closed,
        robot_contact=robot_contact,unsafe_collision=unsafe,relative_speed_mps=relative_speed,
        relative_drift_m=drift,relative_angle_rad=angle,relative_position=relative.tolist(),
        target_position=position.tolist(),target_velocity=velocity.tolist(),target_rotation=rotation.tolist())

class SuspensionDriver(MotionDriver):
    def __init__(self,env,config):
        self.env=env;self.sim=env.sim;self.config=config.suspension
        self.spatial=getattr(config,"spatial",None)
        self.target=config.target;self.record=None;self.active=False
        self.interaction=InteractionController(self.config)
        self.original_pre_action=env._pre_action
        def pre_action(action,policy_step=False):
            self.original_pre_action(action,policy_step)
            if self.active:self.step(float(self.sim.data.time),float(self.sim.model.opt.timestep))
        env._pre_action=pre_action
    def reset(self):
        c=self.config;m=self.sim.model;d=self.sim.data
        obj=self.env.objects_dict[self.target];self.body=m.body_name2id(obj.root_body)
        if len(obj.joints)!=1 or m.jnt_type[m.joint_name2id(obj.joints[0])]!=0:raise ValueError('Target must have a free joint')
        self.mass=float(m.body_mass[self.body]);gravity=-self.mass*m.opt.gravity.copy()
        if np.linalg.norm(gravity)>c.max_gravity_force_n:raise ValueError('Gravity limit cannot support target mass')
        if m.body_gravcomp[self.body]!=0:raise ValueError('Unexpected native gravity compensation')
        if np.any(m.body_inertia[self.body]<=0) or self.mass<=0:raise ValueError('Invalid target inertia or mass')
        self.base_position=self.env.robots[0].part_controllers['right'].origin_pos.copy()
        self.base_rotation=self.env.robots[0].part_controllers['right'].origin_ori.copy()
        self.origin=self.base_position+self.base_rotation@np.array(c.origin_position)
        self.origin_rotation=self.base_rotation@Rotation.from_quat(np.array(c.origin_orientation)[[1,2,3,0]]).as_matrix()
        q=np.r_[self.origin,Rotation.from_matrix(self.origin_rotation).as_quat()[[3,0,1,2]]]
        # The sole target pose write is initial placement at reset, before physics.
        d.set_joint_qpos(obj.joints[0],q);d.set_joint_qvel(obj.joints[0],np.zeros(6));self.sim.forward()
        self.profile=make_suspension_profile(c);self.profile.reset(np.array(c.origin_position),c.seed)
        self.epoch=float(d.time);self.interaction.reset();self.history={'symmetric':c.target_asset=='cylinder'}
        self.last_gravity=gravity.copy();self.last_tracking=np.zeros(3);self.last_torque=np.zeros(3)
        self.previous_wrench=np.zeros(6);self.resume=False;self.failure_reason=None
        self.evidence=contact_evidence(self.env,self.target,self.history)
        self.path_info=self.validate_path()
        if c.start_at_approach:
            from .suspended_assets import initialize_approach
            initialize_approach(self)
            # Recheck actual initial contacts after setting only robot reset pose.
            self.path_info=self.validate_path()
            self.evidence=contact_evidence(self.env,self.target,self.history)
        self.active=True
    def world_reference(self,time):
        if self.resume:
            from .motion import MotionReference
            return MotionReference(self.resume_position.copy(),np.zeros(3),np.zeros(3),'resume_hover',0.)
        ref=self.profile.sample(max(0.,time-self.epoch))
        from .motion import MotionReference
        return MotionReference(self.base_position+self.base_rotation@ref.position,self.base_rotation@ref.velocity,
            self.base_rotation@ref.acceleration,ref.phase,ref.peak_speed_mps)
    def validate_path(self):
        if self.spatial is not None:
            from .spatial_geometry import validate_spatial_path
            return validate_spatial_path(self)
        from .suspension_workspace import validate_path
        return validate_path(self)
    def step(self,sim_time,dt):
        c=self.config;m=self.sim.model;d=self.sim.data;b=self.body
        self.evidence=contact_evidence(self.env,self.target,self.history)
        previous=self.interaction.state
        self.interaction.update(self.evidence,dt,sim_time)
        if previous=='CAPTURED' and self.interaction.state=='RELEASE_TRANSITION' and c.release_behavior=='resume_hover':
            self.resume=True;self.resume_position=d.body_xpos[b].copy();self.origin_rotation=d.body_xmat[b].reshape(3,3).copy()
            # Fixed current reference, finite damped forces; actual velocity is never reset.
            local=self.base_rotation.T@(self.resume_position-self.base_position)
            v=d.get_body_xvelp(self.env.objects_dict[self.target].root_body)
            # Braking clearance must follow the measured velocity direction;
            # the nearest unrelated side wall is not the stopping direction.
            local_v=self.base_rotation.T@v
            recovery=max(0.,c.contact_recovery_s-self.interaction.quiet)
            delay=2*c.fade_s+recovery
            stopping=np.abs(local_v)*delay+local_v**2/(2*max(.01,c.max_tracking_force_n/self.mass))
            local_gravity=self.base_rotation.T@m.opt.gravity
            stopping+=.5*np.abs(local_gravity)*(c.fade_s+recovery)**2
            clearance=np.where(local_v<0,local-np.array(c.workspace_lower),np.array(c.workspace_upper)-local)
            if np.any(stopping+c.safety_margin_m+.035>clearance):self.failure_reason='unsafe_release_braking'
        ref=self.world_reference(sim_time)
        position=d.body_xpos[b];velocity=d.get_body_xvelp(self.env.objects_dict[self.target].root_body)
        angular=d.get_body_xvelr(self.env.objects_dict[self.target].root_body)
        gravity=-self.mass*m.opt.gravity*self.interaction.gravity_weight
        tracking=limit_norm(c.position_kp*(ref.position-position)+c.position_kd*(ref.velocity-velocity)+self.mass*ref.acceleration,c.max_tracking_force_n)*self.interaction.track_weight
        error=Rotation.from_matrix(self.origin_rotation@d.body_xmat[b].reshape(3,3).T).as_rotvec()
        torque=limit_norm(c.orientation_kp*error-c.orientation_kd*angular,c.max_torque_nm)*self.interaction.track_weight
        self.last_gravity+=limit_norm(gravity-self.last_gravity,c.force_rate_nps*dt)
        self.last_tracking+=limit_norm(tracking-self.last_tracking,c.force_rate_nps*dt)
        self.last_torque+=limit_norm(torque-self.last_torque,c.torque_rate_nmps*dt)
        wrench=np.r_[self.last_gravity+self.last_tracking,self.last_torque]
        # xfrc_applied is WORLD force and torque about body COM. No lever-arm torque.
        d.xfrc_applied[b]+=wrench-self.previous_wrench;self.previous_wrench=wrench.copy()
        local=self.base_rotation.T@(position-self.base_position)
        radius=self.path_info['target_collision_radius_m']+c.safety_margin_m
        if np.any(local-radius<np.array(c.workspace_lower)) or np.any(local+radius>np.array(c.workspace_upper)):
            self.failure_reason='actual_target_out_of_bounds'
        if self.evidence['unsafe_collision']:self.failure_reason='unsafe_collision'
        if self.interaction.state in ('TRACKING','CONTACT_YIELD') and np.linalg.norm(ref.position-position)>c.max_tracking_error_m:
            self.failure_reason='excessive_tracking_error'
        if self.record is not None:self.record(self.get_state())
    def get_state(self):
        c=self.config;d=self.sim.data;ref=self.world_reference(float(d.time));b=self.body;i=self.interaction
        return dict(sim_time=float(d.time),motion_time=float(d.time)-self.epoch,reference_position=ref.position.tolist(),
            reference_quaternion_wxyz=Rotation.from_matrix(self.origin_rotation).as_quat()[[3,0,1,2]].tolist(),
            reference_velocity=ref.velocity.tolist(),reference_acceleration=ref.acceleration.tolist(),
            target_position=d.body_xpos[b].tolist(),target_quaternion_wxyz=d.body_xquat[b].tolist(),
            target_velocity=d.get_body_xvelp(self.env.objects_dict[self.target].root_body).tolist(),
            target_angular_velocity=d.get_body_xvelr(self.env.objects_dict[self.target].root_body).tolist(),
            phase=ref.phase,peak_speed_mps=ref.peak_speed_mps,interaction_state=i.state,
            tracking_weight=i.track_weight,gravity_weight=i.gravity_weight,
            applied_force=self.previous_wrench[:3].tolist(),applied_torque=self.last_torque.tolist(),
            gravity_force=self.last_gravity.tolist(),tracking_force=self.last_tracking.tolist(),
            contact_evidence=self.evidence,transitions=i.transitions,gravity_assistance=c.gravity_assistance,
            failure_reason=self.failure_reason,platform_position=ref.position.tolist())
    def close(self):
        self.active=False;self.env._pre_action=self.original_pre_action
        if hasattr(self,'previous_wrench'):self.sim.data.xfrc_applied[self.body]-=self.previous_wrench
        self.record=None
