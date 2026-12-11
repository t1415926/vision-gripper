from types import SimpleNamespace
import numpy as np
import pytest
import torch
from vision_arm.rl.history_critic import ObservationHistory,HistoryStackCritic,ROW_DIM,history_value
from vision_arm.rl.history_training import refreshed_gae

def obs(step,time,visible=True):
    mask=np.zeros((8,8),np.uint8)
    if visible:mask[2:4,2+step%2:4+step%2]=1
    return SimpleNamespace(step=step,sim_time=time,mask=mask)

def test_causal_padding_rates_actions_and_reset():
    h=ObservationHistory({},240);f=np.zeros(2059,np.float32)
    x=h.push(obs(0,0),f).reshape(4,ROW_DIM)
    assert not x[:3].any() and x[-1,-1]==1
    assert np.array_equal(x.reshape(-1),h.push(obs(0,0),f))
    f[2048]=2
    a=np.array([0,0,0,0,0,0,1],np.float32)
    y=h.push(obs(5,.25),f,a).reshape(4,ROW_DIM)
    assert y[-1,2059+7]==pytest.approx(.4)
    assert np.array_equal(y[-1,-9:-2],a)
    assert y[-1,-2]==pytest.approx(5)
    assert np.array_equal(x[-1],y[-2])
    with pytest.raises(ValueError):h.push(obs(0,0),f)
    h.reset();z=h.push(obs(0,0),f).reshape(4,ROW_DIM)
    assert not z[:3].any() and not z[-1,-9:-2].any()

def test_mask_invalid_pairs_and_elapsed_missing():
    h=ObservationHistory({},240);f=np.zeros(2059,np.float32)
    h.push(obs(0,0),f)
    x=h.push(obs(5,.25,False),f).reshape(4,ROW_DIM)[-1,2059:]
    assert not x[16:22].any() and x[22]==pytest.approx(.25/12)
    x=h.push(obs(10,.5),f).reshape(4,ROW_DIM)[-1,2059:]
    assert not x[16:22].any() and x[22]==0

def test_history_order_gradients_padding_and_reload():
    torch.manual_seed(31);net=HistoryStackCritic({});z=torch.randn(3,4,1931);low=torch.randn(3,4,32);low[:,:,-1]=1
    v=net(z,low);assert v.shape==(3,)
    assert not torch.equal(v,net(z.flip(1),low.flip(1)))
    low[:,:2,-1]=0
    before=net(z,low);changed=z.clone();changed[:,:2]=123
    torch.testing.assert_close(before,net(changed,low))
    net(z,low).square().mean().backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    q=HistoryStackCritic({});q.load_state_dict(net.state_dict());torch.testing.assert_close(net(z,low),q(z,low))

def test_refreshed_gae_streams_terminals_and_old_logp():
    class Policy:
        def critic_value(self,f,e):return f[:,0]
    b=dict(feature=torch.tensor([[1.],[2.],[3.],[4.]]),next_feature=torch.tensor([[2.],[99.],[4.],[99.]]),
        critic_extra=torch.zeros(4,1),next_critic_extra=torch.zeros(4,1),reward=torch.tensor([0.,-10.,0.,20.]),
        duration=torch.ones(4,dtype=torch.int64),terminated=torch.tensor([False,True,False,True]),truncated=torch.zeros(4,dtype=torch.bool),
        stream=torch.tensor([0,0,1,1]),advantage=torch.zeros(4),logp=torch.randn(4))
    old=b['logp'].clone();r,m=refreshed_gae(Policy(),b,dict(gamma=.99,gae_lambda=.95))
    assert r['return'][1]==-10 and r['return'][3]==20
    assert r['advantage'][0]<0 and r['advantage'][2]>0
    assert torch.equal(old,b['logp']) and m['critic_fitted_before_actor']
