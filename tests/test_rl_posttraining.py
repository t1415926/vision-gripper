import math
import numpy as np
import pytest
from vision_arm.rl.reward import Reward,RewardConfig
from vision_arm.rl.evaluation import wilson,promote,advance,summarize

def test_time_events_terminal_and_reset():
    r=Reward(RewardConfig());r.reset(.2);totals=[]
    for i in range(10):
        _,p=r.step(.2,.05,np.zeros(7),contact=True,stable=True,reason='success' if i==9 else None,terminated=i==9)
        totals.append(p)
    assert sum(p['time'] for p in totals)==pytest.approx(-.2)
    assert sum(p['contact'] for p in totals)==.5
    assert sum(p['stable'] for p in totals)==2
    assert sum(p['success'] for p in totals)==20
    with pytest.raises(RuntimeError):r.step(.2,.05,np.zeros(7))
    r.reset(.2);_,p=r.step(.2,.05,np.zeros(7),contact=True)
    assert p['contact']==.5 and p['smoothness']==0

def test_discounted_potential_telescopes():
    c=RewardConfig();r=Reward(c);r.reset(.4);dist=[.3,.25,.35,.1];s=0
    for i,d in enumerate(dist):
        _,p=r.step(d,.05,np.zeros(7));s+=c.gamma**i*p['progress']
    assert s==pytest.approx(c.gamma**4*r.potential(.1)-r.potential(.4))

def test_timeout_bootstrap_and_episode_boundary():
    from vision_arm.rl.ppo import gae
    a,_=gae([1,99],[2,0],[10,0],[False,True],[True,False],[5,1])
    assert a[0]==pytest.approx(1+.99**5*10-2)
    b,_=gae([1],[2],[10],[True],[False],[5]);assert b[0]==-1

@pytest.mark.parametrize('bad',[float('nan'),float('inf'),-.1])
def test_invalid_distance_rejected(bad):
    r=Reward(RewardConfig())
    with pytest.raises(ValueError):r.reset(bad)

def test_unsafe_cost_and_normal_contact():
    r=Reward(RewardConfig());r.reset(.3)
    _,normal=r.step(.2,.05,np.zeros(7),contact=True)
    assert normal['failure']==normal['collision']==0
    _,unsafe=r.step(.2,.05,np.zeros(7),reason='unsafe_collision',terminated=True,collision=1)
    assert unsafe['failure']==-20 and unsafe['collision']==-.01

def test_terminal_phi_and_truncation_phi_differ():
    c=RewardConfig();a=Reward(c);b=Reward(c);a.reset(.3);b.reset(.3)
    _,x=a.step(.2,.05,np.zeros(7),reason='success',terminated=True)
    _,y=b.step(.2,.05,np.zeros(7),reason='timeout')
    assert x['progress']==pytest.approx(3) and y['progress']==pytest.approx(3-.99*2)

def test_ppo_finite_and_checkpoint(tmp_path):
    import torch
    from vision_arm.rl.ppo import ResidualPolicy,update
    torch.manual_seed(42);p=ResidualPolicy(2);opt=torch.optim.Adam(p.parameters(),lr=.0001)
    f=torch.randn(8,2059);e=torch.zeros(8,2,7)
    with torch.no_grad():_,z,logp,value=p.act(f,e)
    before=p.actor.weight.detach().clone()
    cfg=dict(epochs=2,minibatch=4,clip=.2,value_coef=.5,entropy_coef=.0001,bc_coef=.1,max_grad_norm=.5,target_kl=.02)
    m=update(p,opt,dict(feature=f,expert=e,latent=z,logp=logp,value=value,advantage=torch.arange(8).float(),**{'return':torch.ones(8)}),cfg)
    assert all(math.isfinite(v) for v in m.values())
    assert not torch.equal(before,p.actor.weight)
    torch.save(dict(policy=p.state_dict(),optimizer=opt.state_dict()),tmp_path/'p.pt')
    q=ResidualPolicy(2);q.load_state_dict(torch.load(tmp_path/'p.pt',weights_only=True)['policy'])
    assert torch.equal(p.act(f,e,True)[0],q.act(f,e,True)[0])

def test_seed_reproducible_and_expert_initialization():
    import torch
    from vision_arm.rl.ppo import ResidualPolicy
    p=ResidualPolicy(5);f=torch.zeros(1,2059);e=torch.linspace(-.9,.9,35).reshape(1,5,7)
    with torch.no_grad():
        a=p.act(f,e,True)[0]
        torch.testing.assert_close(a,e)
        torch.manual_seed(27);a=p.act(f,e)[0]
        torch.manual_seed(27);b=p.act(f,e)[0]
        assert torch.equal(a,b) and torch.max(a.abs())<=1

def test_wilson_and_promotion_requires_both_suites():
    assert wilson(136,200)==pytest.approx([.6124797339,.7407357039])
    assert not promote({}, {})['promote']
    assert not advance(0,dict(physical_audit=False,groups={}))

def test_equal_returns_do_not_promote_and_safety_blocks():
    row=dict(success=True,reason='success',family='tilted',sim_seconds=5.,steps=100,
        full_mask_visible=True,tracking_error_m=.01,collisions=0,reward_parts={},physical_audit=True)
    report=summarize([dict(row,family=f) for f in ('tilted','side','geometry','intercept') for _ in range(50)])
    report['case_digest']='same'
    assert not promote(dict(fixed=report,fresh=report),dict(fixed=report,fresh=report))['promote']

def test_environment_error_invalidates_rate_and_promotion():
    row=dict(success=False,reason="environment_or_policy_error",error="spatial_pose_ik_failed",family="geometry",
        sim_seconds=0.,steps=0,full_mask_visible=False,tracking_error_m=None,collisions=0,reward_parts={},physical_audit=False)
    report=summarize([row]);report["case_digest"]="fixed"
    assert report["groups"]["all"]["n"]==1
    assert report["groups"]["all"]["errors"]==1
    assert report["groups"]["all"]["rate"] is None
    assert report["groups"]["all"]["wilson95"] is None
    assert not report["physical_audit"]
    assert not promote(dict(fixed=report,fresh=report),dict(fixed=report,fresh=report))["promote"]
