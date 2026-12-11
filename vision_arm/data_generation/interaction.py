"""Contact-driven interaction, independent of success evaluation. Simulation seconds."""
import numpy as np

class InteractionController:
    def __init__(self,config):self.config=config;self.reset()
    def reset(self):
        self.state='TRACKING';self.track_weight=1.;self.gravity_weight=1.
        self.confirm=0.;self.lost=0.;self.quiet=0.;self.transitions=[];self.released=False
    def transition(self,state,reason,time):
        self.transitions.append(dict(from_state=self.state,to_state=state,reason=reason,sim_time=time))
        self.state=state
    def update(self,evidence,dt,time):
        c=self.config;prior=self.state
        qualified=(evidence['bilateral'] and evidence['closed'] and evidence['relative_speed_mps']<c.relative_speed_mps
                   and evidence['relative_drift_m']<c.relative_position_m and evidence['relative_angle_rad']<c.relative_angle_rad)
        self.confirm=self.confirm+dt if qualified else 0.
        self.lost=0. if evidence['bilateral'] and evidence['closed'] else self.lost+dt
        self.quiet=0. if evidence['robot_contact'] else self.quiet+dt
        if self.state in ('TRACKING','CONTACT_YIELD'):
            if self.confirm>=c.capture_confirm_s:self.transition('CAPTURED','stable_bilateral_grasp',time)
            elif evidence['robot_contact'] and self.state=='TRACKING':self.transition('CONTACT_YIELD','robot_target_contact',time)
            elif self.state=='CONTACT_YIELD' and self.quiet>=c.contact_recovery_s:self.transition('TRACKING','contact_cleared_hysteresis',time)
        elif self.state=='CAPTURED' and self.lost>=c.release_hysteresis_s:
            self.released=True;self.transition('RELEASE_TRANSITION','grasp_lost_or_open_hysteresis',time)
        elif self.state=='RELEASE_TRANSITION' and c.release_behavior=='resume_hover' and self.quiet>=c.contact_recovery_s:
            self.transition('TRACKING','resume_current_pose',time)
        track=1. if self.state=='TRACKING' else c.contact_weight if self.state=='CONTACT_YIELD' else 0.
        gravity=0. if self.state in ('CAPTURED','RELEASE_TRANSITION') and not (self.state=='CAPTURED' and c.gravity_assistance) else 1.
        self.track_weight+=float(np.clip(track-self.track_weight,-dt/c.fade_s,dt/c.fade_s))
        self.gravity_weight+=float(np.clip(gravity-self.gravity_weight,-dt/c.fade_s,dt/c.fade_s))
        return prior!=self.state
