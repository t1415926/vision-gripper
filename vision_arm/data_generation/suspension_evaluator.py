"""Independent physical-grasp/unsupported-transport acceptance, no FSM label access."""
import numpy as np
from .experts.base import check_identity
from .suspension_driver import contact_evidence

class SuspensionEvaluator:
    def __init__(self,config,scene):self.config=config;self.scene=scene;self.reset()
    def reset(self,target=None):
        self.target=target;self.last_step=None;self.anchor=None;self.hold_count=0
        self.duration=0.;self.ever=False;self.previous_time=None
        self.history={'symmetric':self.config.suspension.target_asset=='cylinder'}
        self.references={};self.wrong_counts={}
    def update(self,obs,truth):
        check_identity(self.target,obs,truth)
        if self.last_step is not None and obs.step_index!=self.last_step+1:raise ValueError('Evaluator requires consecutive observations')
        self.last_step=obs.step_index;c=self.config.suspension
        e=self.scene.sim._env.env
        evidence=contact_evidence(e,self.target.name,self.history)
        state=self.scene.sim.motion_driver.get_state()
        # Check actual channel forces and actual total wrench, not commanded weight or FSM tag.
        gravity=np.linalg.norm(state['gravity_force']);tracking=np.linalg.norm(state['tracking_force'])
        torque=np.linalg.norm(state['applied_torque'])
        actual=e.sim.data.xfrc_applied[truth.target.body_id]
        force_ok=(tracking<=c.assistance_force_tolerance_n and torque<=c.assistance_torque_tolerance_nm)
        if not c.gravity_assistance:
            force_ok &= gravity<=c.assistance_force_tolerance_n and np.linalg.norm(actual[:3])<=c.assistance_force_tolerance_n and np.linalg.norm(actual[3:])<=c.assistance_torque_tolerance_nm
        else:
            # Assisted mode may supply only configured gravity, never tracking or hidden wrench.
            force_ok &= (np.linalg.norm(actual[:3]-np.array(state['gravity_force']))<=c.assistance_force_tolerance_n
                         and np.linalg.norm(actual[3:])<=c.assistance_torque_tolerance_nm)
        bilateral=(truth.grasped and evidence['bilateral'] and evidence['closed'])
        stable=(bilateral and evidence['relative_speed_mps']<c.relative_speed_mps
            and evidence['relative_drift_m']<c.relative_position_m and evidence['relative_angle_rad']<c.relative_angle_rad)
        wrong=[name for name,value in getattr(truth,"objects",{}).items() if name!=self.target.name and value['grasped']]
        qualified=not wrong and stable and force_ok and not state['failure_reason'] and not evidence['unsafe_collision']
        dt=0. if self.previous_time is None else obs.sim_time-self.previous_time;self.previous_time=obs.sim_time
        slipped=self.hold_count>0 and not qualified
        if qualified:
            if self.anchor is None:self.anchor=truth.position.copy()
            self.duration+=dt;self.hold_count+=1
        else:self.anchor=None;self.duration=0.;self.hold_count=0
        distance=0. if self.anchor is None else float(np.linalg.norm(truth.position-self.anchor))
        success=qualified and self.duration>=c.evaluation_hold_s and distance>=c.transport_distance_m
        self.ever|=success
        return dict(custom_success=bool(success),benchmark_success=None,target_dz=0.,target_contact=bool(bilateral),
            hold_count=self.hold_count,slipped=bool(slipped),wrong_targets=wrong,failure_reason=('wrong_target_grasp' if wrong else state['failure_reason']),
            physical_contact=evidence,assistance_removed=bool(force_ok),actual_external_wrench=actual.tolist(),
            unassisted_hold_s=self.duration,transport_distance_m=distance,
            acceptance_mode='gravity_assisted_teaching' if c.gravity_assistance else 'fully_unassisted',
            thresholds=c.to_dict())
