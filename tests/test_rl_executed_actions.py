import itertools
from types import MethodType
import pytest
import torch
from vision_arm.rl.action_distribution import ExecutedActionDistribution as Dist, VERSION


def make(mean=0., locked=False, mask=None, steps=3):
    m=torch.full((1,steps,7),float(mean),dtype=torch.float64)
    return Dist(m,torch.full_like(m,.3),torch.tensor([locked]),mask)


def test_absorbing_gripper_probability_sums_to_one_and_matches_gaussian_sign():
    d=make(.2);close=torch.distributions.Normal(0.,1.).cdf(torch.tensor(.2/.3)).item()
    # Unique executed command histories: close at first/second/third, or never.
    histories=[[-1,-1,-1],[-1,-1,1],[-1,1,1],[1,1,1]]
    probabilities=[]
    for signs in histories:
        z=torch.zeros_like(d.mean);z[0,:,-1]=torch.tensor(signs)
        probabilities.append(d.log_prob(z)[...,-1].sum().exp().item())
    assert sum(probabilities)==pytest.approx(1.)
    assert probabilities==pytest.approx([(1-close)**3,(1-close)**2*close,(1-close)*close,close],rel=1e-6)


def test_lock_and_execution_prefix_have_no_likelihood_or_gradient_afterward():
    mean=torch.zeros(1,3,7,requires_grad=True)
    d=Dist(mean,torch.ones_like(mean),torch.tensor([False]),torch.tensor([[1.,1.,0.]]))
    z=torch.zeros_like(mean);z[0,:,-1]=torch.tensor([1.,-1.,1.])
    lp=d.log_prob(z);assert lp[0,1,-1]==0 and not lp[0,2].any()
    a=d.actions(z);assert a[0,:,-1].tolist()==[1.,1.,1.]
    lp.sum().backward();assert not mean.grad[0,2].any() and mean.grad[0,1,-1]==0
    locked=make(locked=True);assert not locked.log_prob(z.double())[...,-1].any()
    assert not locked.entropy()[...,-1].any()
    assert (locked.actions(z.double())[...,-1]==1).all()
    # A fresh episode is open again; prior episode closure is not retained by distribution.
    assert (make().actions(-torch.ones(1,3,7))[...,-1]==-1).all()


def test_same_sign_latent_amplitudes_have_same_binary_likelihood():
    d=make();a=torch.zeros_like(d.mean);b=a.clone();a[...,-1]=.01;b[...,-1]=4
    torch.testing.assert_close(d.log_prob(a)[...,-1],d.log_prob(b)[...,-1])


def test_conditional_analytic_kl_matches_enumerated_binary_sequence_kl():
    old=make(-.1);new=make(.15);joint_kl=0.;conditional_kl=0.
    for signs in [[-1,-1,-1],[-1,-1,1],[-1,1,1],[1,1,1]]:
        z=torch.zeros_like(old.mean);z[0,:,-1]=torch.tensor(signs)
        l0=old.log_prob(z)[...,-1].sum();l1=new.log_prob(z)[...,-1].sum()
        joint_kl+=l0.exp()*(l0-l1)
        conditional_kl+=l0.exp()*new.kl_parts(old.mean,old.scale,z)[...,-1].sum()
    torch.testing.assert_close(joint_kl,conditional_kl)
    assert not new.kl_parts(new.mean,new.scale,z).any()


def test_extreme_logits_are_finite_and_zero_prefix_is_ignored():
    mean=torch.full((2,3,7),3.8,requires_grad=True);mean.data[1].neg_()
    d=Dist(mean,torch.full_like(mean,.082),torch.tensor([False,True]),torch.tensor([[1.,0.,0.],[1.,1.,0.]]))
    z=-torch.ones_like(mean)
    loss=d.log_prob(z).sum()+d.entropy().sum()+d.kl_parts(mean.detach()+.001,d.scale,z).sum()
    assert torch.isfinite(loss);loss.backward();assert torch.isfinite(mean.grad).all()
    with pytest.raises(ValueError):make(mask=torch.tensor([[1.,0.,1.]]))


def test_real_ppo_update_with_analytic_guard_and_checkpoint_reload(tmp_path):
    from test_rl_critic_v4 import config
    from vision_arm.rl.ppo import policy_from_config,optimizer_from_config,update
    torch.set_num_threads(1);torch.manual_seed(81)
    cfg=dict(config(),minibatch=2,actor_effective_batch=8,kl_check_batch=8,kl_check_interval=2,
             kl_estimator='analytic-executed-prefix-v1',target_kl=.03)
    p=policy_from_config(cfg);original=p.forward
    def forward(self,f,e,critic_extra=None,actor_observation=None):
        d,v,r=original(f,e,critic_extra)
        return Dist(d.mean,d.scale,actor_observation['gripper_locked'],actor_observation['execution_mask']),v,r
    p.forward=MethodType(forward,p)
    n=16;f=torch.randn(n,2059);e=torch.zeros(n,2,7);extra=torch.rand(n,7)
    obs=dict(gripper_locked=torch.arange(n)%2==0,execution_mask=torch.ones(n,2),rgb=torch.zeros(n,1))
    obs['execution_mask'][0,1]=0
    with torch.no_grad():
        d,v,_=p(f,e,extra,obs);z=d.sample();logp=d.log_prob(z).sum((-1,-2))
    b=dict(feature=f,expert=e,critic_extra=extra,latent=z,logp=logp,value=v,
           behavior_mean=d.mean.detach(),behavior_scale=d.scale.detach(),advantage=torch.randn(n),
           **{'return':torch.linspace(-5,20,n)},**{'actor_'+k:x for k,x in obs.items()})
    opt=optimizer_from_config(p,cfg);m=update(p,opt,b,cfg)
    assert m['analytic_kl_estimator'] and m['kl_check_batch']==8 and m['actor_updates']>0
    assert all(torch.isfinite(torch.tensor(float(v))) for v in m.values())
    torch.save(dict(policy=p.state_dict(),optimizer=opt.state_dict()),tmp_path/'state.pt')
    saved=torch.load(tmp_path/'state.pt',weights_only=False);p.load_state_dict(saved['policy']);opt.load_state_dict(saved['optimizer'])
    # Force a known large gripper shift: exact guard must stop Actor but still train Critic.
    b['behavior_mean']=b['behavior_mean'].clone();b['behavior_mean'][...,-1]+=1
    m=update(p,opt,b,cfg)
    assert m['actor_kl_stopped'] and m['actor_updates']==0 and m['critic_updates']>0


def test_semantics_resume_is_explicit_and_rejects_other_changes():
    from vision_arm.rl.resume import validate_resume_config
    old=dict(workers=16,rollout_decisions=16,learning_rate=3e-7)
    new=dict(old,action_distribution_version=VERSION,resume_action_semantics_change='binary-gripper-kl-v1',
             kl_estimator='analytic-executed-prefix-v1',kl_check_batch=64,kl_check_interval=4,
             single_grasp={'lock_after_close':True})
    old['single_grasp']=new['single_grasp']
    validate_resume_config(old,new)
    with pytest.raises(ValueError):validate_resume_config(old,dict(new,learning_rate=1e-3))
