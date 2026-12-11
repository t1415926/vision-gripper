"""Critic observability, gradient separation, KL isolation and optimizer resume."""
from types import SimpleNamespace
import io
import numpy as np
import pytest
import torch
from vision_arm.rl.ppo import (CRITIC_VERSION,critic_observation,policy_from_config,
    optimizer_from_config,update,gae)

def config():
    return dict(execute_steps=2,critic_version=CRITIC_VERSION,learning_rate=3e-5,
        critic_learning_rate=3e-5,epochs=2,minibatch=4,clip=.1,value_coef=.5,
        entropy_coef=.0001,bc_coef=.2,target_kl=.015,max_grad_norm=.5)

def batch(policy,n=8):
    f=torch.randn(n,2059);e=torch.zeros(n,2,7);extra=torch.rand(n,7)
    with torch.no_grad():a,z,logp,value=policy.act(f,e,critic_extra=extra)
    return dict(feature=f,expert=e,critic_extra=extra,latent=z,logp=logp,value=value,
        advantage=torch.randn(n),**{'return':torch.linspace(-5,20,n)})

def test_mask_and_actual_horizon():
    mask=np.zeros((10,20),np.uint8);mask[2:6,4:12]=1
    o=SimpleNamespace(mask=mask,step=60)
    x=critic_observation(o,240)
    assert x.tolist()==pytest.approx([.4,.4,.4,.4,.16,1.,.75])
    assert critic_observation(o,320)[-1]==pytest.approx(.8125)
    o.mask[:]=0
    assert critic_observation(o,240)[:6].tolist()==[0.]*6
    with pytest.raises(ValueError):critic_observation(o,0)

def test_extra_inputs_never_change_actor():
    torch.manual_seed(42);p=policy_from_config(config());b=batch(p)
    d1,v1,_=p(b['feature'],b['expert'],b['critic_extra'])
    d2,v2,_=p(b['feature'],b['expert'],1-b['critic_extra'])
    assert torch.equal(d1.mean,d2.mean) and torch.equal(d1.scale,d2.scale)
    assert not torch.equal(v1,v2)
    v1.sum().backward()
    assert all(x.grad is None for x in p.actor_parameters())
    assert any(x.grad is not None for x in p.critic.parameters())

def test_kl_cannot_stop_critic_and_both_optimizers_reload():
    torch.manual_seed(5);cfg=config();p=policy_from_config(cfg);b=batch(p)
    b['logp']+=100  # deliberately force the KL guard before any actor step
    before={k:v.clone() for k,v in p.state_dict().items()}
    opt=optimizer_from_config(p,cfg);m=update(p,opt,b,cfg)
    assert m['actor_updates']==0 and m['actor_kl_stopped']
    assert m['critic_updates']==4
    assert all(torch.equal(before[k],v) for k,v in p.state_dict().items() if not k.startswith('critic.'))
    assert any(not torch.equal(before[k],v) for k,v in p.state_dict().items() if k.startswith('critic.'))
    assert all(np.isfinite(v) for v in m.values())
    f=io.BytesIO();torch.save(dict(policy=p.state_dict(),optimizer=opt.state_dict()),f);f.seek(0)
    saved=torch.load(f,weights_only=False);q=policy_from_config(cfg);q.load_state_dict(saved['policy'])
    opt2=optimizer_from_config(q,cfg);opt2.load_state_dict(saved['optimizer'])
    assert opt2.critic.state_dict()['state']
    assert torch.equal(p(b['feature'],b['expert'],b['critic_extra'])[1],q(b['feature'],b['expert'],b['critic_extra'])[1])

def test_timeout_no_bootstrap_and_boundary_bootstrap():
    a,r=gae([-2.],[1.],[100.],[True],[False],[1])
    assert r[0]==pytest.approx(-2.)
    a,r=gae([0.],[1.],[10.],[False],[False],[5],gamma=.99)
    assert r[0]==pytest.approx(.99**5*10.)

def test_unknown_model_version_rejected():
    cfg=config();cfg['critic_version']='unknown'
    with pytest.raises(ValueError):policy_from_config(cfg)


def test_empty_validation_shard_writes_rows(tmp_path):
    from scripts.posttrain_spatial_ppo import eval_cases
    cp=tmp_path/'expert';cp.mkdir();(cp/'model.safetensors').write_bytes(b'not-loaded-in-empty-shard')
    cfg=dict(noise_seed=1,num_steps=10,execute_steps=5,checkpoint=str(cp),gamma=.99,reward={})
    root=tmp_path/'empty-shard'
    report=eval_cases(root,[],cfg,None)
    import json
    assert json.loads((root/'rows.json').read_text())==[]
    assert (root/'summary.json').exists()
