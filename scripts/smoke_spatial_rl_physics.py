"""Isolated physical interventions, never demonstrations or policy training data."""
import argparse,json,os
from pathlib import Path
import numpy as np
from vision_arm.rl.env import PhysicalEnv
from vision_arm.data_generation.experts.registry import create
from vision_arm.data_generation.experts.base import read_truth

def main():
    p=argparse.ArgumentParser();p.add_argument('--cases',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    root=Path(a.output).resolve();root.mkdir(parents=True,exist_ok=False)
    case=json.loads((Path(a.cases)/'cases.json').read_text())['fixed'][0]
    env=PhysicalEnv(case['config'],root/'env');report={}
    try:
        o=env.reset();initial={k:np.array(getattr(o,k),copy=True) for k in ('rgb','mask','state')}
        for _ in range(3):env.step(np.array([0,0,0,0,0,0,-1],np.float32))
        env.cut();o=env.reset()
        report['reset_equal']={k:bool(np.array_equal(v,getattr(o,k))) for k,v in initial.items()}
        assert all(report['reset_equal'].values())
        assert env.steps==0 and not env.reward.seen and env.reward.previous is None
        assert not env.backend.scene.sim.motion_driver.interaction.transitions
        expert=create('spatial-multi-expert-v2',env.backend.config);expert.reset(env.backend.scene.target)
        injected=False;audited=False;success=False
        for i in range(case['config']['max_steps']):
            b=env.backend;d=b.scene.sim._env.env.sim.data;body=b.scene.target.body_id
            pulse=bool(not injected and env.ev['unassisted_hold_s']>=b.config.suspension.evaluation_hold_s)
            if pulse:
                # Explicit external intervention: test actual wrench, not driver FSM flags.
                d.xfrc_applied[body,0]+=.05;injected=True
            action=expert.act(b.frame,read_truth(b.scene))
            o,r,term,trunc,info=env.step(np.clip(action,-1,1))
            if pulse:
                assert not info['evaluation']['assistance_removed']
                assert not info['evaluation']['custom_success']
                report['force_injection_rejected']=True;audited=True
                d.xfrc_applied[body,0]-=.05
            if term or trunc:
                success=info['reason']=='success';report['final_episode']=info['episode'];break
        assert audited,'Probe never reached physical hold'
        assert success,info
        report['success_after_external_force_removed']=True
        report['event_totals']=env.sums
        assert env.sums['contact']==env.reward.c.contact
        assert env.sums['stable']==env.reward.c.stable
        assert env.sums['success']==env.reward.c.success
        assert np.isclose(env.sums['time'],-env.reward.c.c_time*env.steps,atol=1e-8)
        for operation in (lambda:env.step(np.zeros(7)),lambda:env.reward.step(.1,.05,np.zeros(7))):
            try:operation()
            except RuntimeError:pass
            else:raise AssertionError('Post-terminal step accepted')
        report['post_terminal_rejected']=True
        report['independent_mask_audit']=b.independent_mask_audit();assert report['independent_mask_audit']['equal']
        report['passed']=True
    finally:
        env.close();(root/'physics-smoke.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
