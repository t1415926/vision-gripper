"""Rail-mounted physical carrier; profiles are independent of this MuJoCo driver."""
from dataclasses import replace
import xml.etree.ElementTree as ET
import numpy as np
from .motion import make_profile

PLATFORM='motion_carrier'


def validate_scene(config):
    if not config.motion.enabled:return
    from .layouts import get_layout
    if config.suite!='custom_cube' or config.task_name=='cube_tabletop':
        raise ValueError('Motion requires a registered custom tabletop scene with object geometry')
    layout=get_layout(config.task_name)
    spec=layout.get('spec',{})
    targets=[o for o in spec.get('objects',[]) if o['name']==config.target and o['role']=='target']
    if len(targets)!=1 or targets[0]['asset'] not in ('box','cylinder','butter','cream_cheese'):
        raise ValueError('Motion supports registered box, cylinder, butter and cream_cheese targets; unsupported target asset')
    if config.settle_steps!=20 or config.lift_height_m!=.08 or config.hold_steps!=10:
        raise ValueError('Motion requires settle_steps=20, lift_height_m=0.08, hold_steps=10')


def install_carrier(env, target_name):
    """Size the same physical asset for static/moving from the target footprint."""
    target=env.objects_dict[target_name]
    radius=float(target.horizontal_radius)
    if not np.isfinite(radius) or not 0<radius<=.065:
        raise ValueError('Target footprint cannot be safely supported by motion carrier')
    if len(target.joints)!=1:
        raise ValueError('Motion requires a single free-joint target')
    half=max(.045,radius+.008)
    size=f'{half} {half} .006'
    body=ET.SubElement(env.model.worldbody,'body',name=PLATFORM,pos='0 0 .907')
    for axis,vec in [('x','1 0 0'),('y','0 1 0')]:
        ET.SubElement(body,'joint',name=PLATFORM+'_'+axis,type='slide',axis=vec,damping='0',armature='.01')
    ET.SubElement(body,'geom',name=PLATFORM+'_geom',type='box',size=size,mass='1',
        rgba='.3 .35 .4 1',friction='1 .005 .0001',solref='.01 1',solimp='.95 .99 .001',group='0')
    ET.SubElement(body,'geom',name=PLATFORM+'_visual',type='box',size=size,mass='0',
        rgba='.3 .35 .4 1',contype='0',conaffinity='0',group='1')
    env.hard_reset=False
    env.reset_from_xml_string(env.model.get_xml())

class MotionDriver:
    def reset(self): raise NotImplementedError
    def step(self, sim_time, dt): raise NotImplementedError
    def get_state(self): raise NotImplementedError
    def close(self): pass

class RailMotionDriver(MotionDriver):
    def __init__(self, env, config):
        self.env=env;self.config=config;self.sim=env.sim
        self.requested_motion=replace(config.motion,start_delay_s=config.settle_steps/config.control_hz+config.motion.start_delay_s)
        self.profile=make_profile(self.requested_motion)
        m=self.sim.model
        self.body=m.body_name2id(PLATFORM);self.geom=m.geom_name2id(PLATFORM+'_geom')
        self.half_size=m.geom_size[self.geom].copy()
        self.target_body=m.body_name2id(env.objects_dict[config.target].root_body)
        self.qpos=[m.get_joint_qpos_addr(PLATFORM+'_'+a) for a in ('x','y')]
        self.dofs=[m.get_joint_qvel_addr(PLATFORM+'_'+a) for a in ('x','y')]
        self.original_pre_action=env._pre_action
        self.record=None
        def pre_action(action, policy_step=False):
            self.original_pre_action(action,policy_step)
            self.step(float(self.sim.data.time),float(m.opt.timestep))
        env._pre_action=pre_action

    def reset(self):
        d=self.sim.data;m=self.sim.model
        target=self.env.objects_dict[self.config.target]
        p=d.get_joint_qpos(target.joints[0]).copy()
        self.origin=np.array([p[0],p[1],.907])
        m.body_pos[self.body]=self.origin
        # Reset placement only: original free target, no equality constraint.
        p[2]+=.014;d.set_joint_qpos(target.joints[0],p)
        d.qpos[self.qpos]=0;d.qvel[self.dofs]=0
        self.epoch=float(d.time)
        self.profile.reset(self.origin,self.config.motion.seed)
        self.sim.forward()
        workspace=self.workspace()
        self.profile=workspace.plan(self.requested_motion,self.origin)
        self.path_info=dict(type=self.config.motion.type,resolved_config=self.profile.config.to_dict(),
            center=getattr(self.profile,'center',self.origin).tolist(),bounds=[x.tolist() for x in self.profile.bounds()],
            platform_half_size_m=self.half_size.tolist(),working_area_xy=[workspace.lower[:2].tolist(),workspace.upper[:2].tolist()],
            checked_obstacles=len(workspace.obstacles),preview_duration_s=getattr(self.profile,'preview_duration',lambda:6.)())
        self.check_sweep()
        self.last_force=np.zeros(2)
        self.start_time=self.epoch+self.config.settle_steps/self.config.control_hz+self.config.motion.start_delay_s

    def workspace(self):
        from .motion_workspace import MotionWorkspace
        m=self.sim.model;d=self.sim.data
        table=m.geom_name2id('table_collision')
        if not np.allclose(d.geom_xmat[table].reshape(3,3),np.eye(3),atol=1e-8):
            raise ValueError('Motion requires a horizontal unrotated table')
        table_lo=d.geom_xpos[table]-m.geom_size[table];table_hi=d.geom_xpos[table]+m.geom_size[table]
        if abs(table_hi[2]-.9)>1e-6:raise ValueError('Unsupported table height')
        lower=np.maximum(table_lo,[-.45,-.48,-np.inf]);upper=np.minimum(table_hi,[.40,.48,np.inf])
        obstacles=[]
        for name,obj in self.env.objects_dict.items():
            if name==self.config.target:continue
            p=d.body_xpos[m.body_name2id(obj.root_body)];r=float(obj.horizontal_radius)
            if not np.isfinite(r) or r<=0:raise ValueError('Invalid obstacle geometry: '+name)
            # Vertical extrusion: reject all routes through other objects regardless of height.
            obstacles.append(('object '+name,p-np.array([r,r,1]),p+np.array([r,r,1])))
        # All collidable fixed scene/robot geoms, excluding table and target descendants.
        object_bodies={m.body_name2id(obj.root_body) for obj in self.env.objects_dict.values()}
        for g in range(m.ngeom):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]) or g==table:continue
            ancestor=int(m.geom_bodyid[g]);skip=False
            while ancestor>0:
                if ancestor in object_bodies or ancestor==self.body:skip=True;break
                ancestor=int(m.body_parentid[ancestor])
            if skip:continue
            name=m.geom_id2name(g) or str(g)
            # Boxes use exact world AABBs; finite primitive/mesh spheres are conservative.
            if m.geom_type[g]==6:extent=np.abs(d.geom_xmat[g].reshape(3,3))@m.geom_size[g]
            else:
                radius=float(m.geom_rbound[g])
                if radius<=0:continue # floor plane below tabletop
                extent=np.full(3,radius)
            center=d.geom_xpos[g]
            obstacles.append(('geometry '+name,center-extent,center+extent))
        target=self.env.objects_dict[self.config.target]
        height=float(np.asarray(target.top_offset)[2]-np.asarray(target.bottom_offset)[2])
        if not np.isfinite(height) or not 0<height<=.20:raise ValueError('Unsupported target height')
        # 3 mm reserve for contact tracking/slip, conservative target footprint inside carrier.
        below=self.half_size+np.array([.003,.003,0.])
        above=np.array([below[0],below[1],.006+height+.015])
        return MotionWorkspace(lower,upper,obstacles,below,above)

    def check_sweep(self):
        self.workspace().validate(self.profile)
        d=self.sim.data;m=self.sim.model
        for i in range(d.ncon):
            c=d.contact[i]
            if self.geom in (c.geom1,c.geom2) and c.dist<-.0005:raise ValueError('Initial carrier penetration')
            if self.target_body in (m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]) and c.dist<-.0005:
                raise ValueError('Initial target penetration')

    def step(self, sim_time, dt):
        ref=self.profile.sample(max(0.,sim_time-self.epoch))
        d=self.sim.data
        # Bounded generalized forces, never writes target/platform qpos during execution.
        error=ref.position[:2]-(self.origin[:2]+d.qpos[self.qpos])
        velocity=d.qvel[self.dofs]
        force=np.clip(800*error+60*(ref.velocity[:2]-velocity)+1.01*ref.acceleration[:2],-10,10)
        d.qfrc_applied[self.dofs]=force;self.last_force=force
        if self.record is not None:self.record(self.get_state())

    def get_state(self):
        d=self.sim.data;t=float(d.time);ref=self.profile.sample(max(0.,t-self.epoch))
        return dict(sim_time=t,motion_time=t-self.epoch,reference_position=ref.position.tolist(),
            reference_quaternion_wxyz=[1.,0.,0.,0.],reference_velocity=ref.velocity.tolist(),reference_acceleration=ref.acceleration.tolist(),
            phase=ref.phase,peak_speed_mps=ref.peak_speed_mps,motion_start_sim_time=self.start_time,
            platform_position=d.body_xpos[self.body].tolist(),platform_quaternion_wxyz=d.body_xquat[self.body].tolist(),platform_velocity=d.qvel[self.dofs].tolist(),
            target_position=d.body_xpos[self.target_body].tolist(),target_quaternion_wxyz=d.body_xquat[self.target_body].tolist(),
            target_velocity=d.get_body_xvelp(self.env.objects_dict[self.config.target].root_body).tolist(),
            applied_force=self.last_force.tolist())

    def close(self):
        self.env._pre_action=self.original_pre_action
        self.sim.data.qfrc_applied[self.dofs]=0
        self.record=None
