"""Effective actor batches match full-batch gradients, including short tails."""
import copy
import pytest
import torch
from test_rl_critic_v4 import config,batch
from vision_arm.rl.ppo import policy_from_config,optimizer_from_config,update

@pytest.mark.parametrize('n',[16,18])
def test_accumulation_matches_direct_batch(n):
    torch.set_num_threads(1);torch.manual_seed(51)
    cfg=dict(config(),epochs=1,target_kl=1e8,actor_effective_batch=16,critic_minibatch=8)
    p=policy_from_config(cfg);q=copy.deepcopy(p);b=batch(p,n)
    torch.manual_seed(101);a=update(p,optimizer_from_config(p,cfg),b,dict(cfg,minibatch=2))
    torch.manual_seed(101);d=update(q,optimizer_from_config(q,cfg),b,dict(cfg,minibatch=16))
    assert a['actor_updates']==d['actor_updates']==(n+15)//16
    assert a['actor_samples_updated']==d['actor_samples_updated']==n
    for k,v in p.state_dict().items():
        torch.testing.assert_close(v,q.state_dict()[k],rtol=2e-4,atol=2e-6)


def test_rejected_partial_group_never_steps_actor():
    torch.set_num_threads(1);torch.manual_seed(52)
    cfg=dict(config(),epochs=1,minibatch=2,actor_effective_batch=8)
    p=policy_from_config(cfg);b=batch(p,8)
    torch.manual_seed(102);order=torch.randperm(8)
    b['logp'][order[2:4]]+=100
    before={k:v.clone() for k,v in p.state_dict().items()}
    torch.manual_seed(102);m=update(p,optimizer_from_config(p,cfg),b,cfg)
    assert m['actor_updates']==0 and m['actor_kl_stopped']
    assert m['actor_discarded_accumulation_samples']==2
    assert m['actor_kl_check_count']==2 and m['actor_kl_check_mean']>.015
    assert m['critic_updates']>0
    for k,v in p.state_dict().items():
        if not k.startswith('critic.'):assert torch.equal(v,before[k])
