import io
import pytest
import torch
from vision_arm.rl.history_critic import HistoryGRUCritic, GRU_VERSION
from vision_arm.rl.resume import validate_resume_config


def inputs(length=8):
    torch.manual_seed(52)
    z=torch.randn(3,length,1931,requires_grad=True)
    low=torch.randn(3,length,32);low[:,:,-1]=1
    return z,low


def test_gru_padding_order_and_burnin_gradients():
    net=HistoryGRUCritic(dict(critic_history_length=8,critic_gru_burn_in=2))
    z,low=inputs();low[:,:2,-1]=0
    y=net(z,low)
    other=z.detach().clone();other[:,:2]=999
    torch.testing.assert_close(y,net(other,low))
    assert not torch.equal(y,net(z.flip(1),torch.cat([low[:,:2],low[:,2:].flip(1)],1)))
    y.sum().backward()
    assert not z.grad[:,:4].any()  # padding plus two valid burn-in rows
    assert z.grad[:,4:].abs().sum()>0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    low[:,3,-1]=0
    with pytest.raises(ValueError,match='left padded'):net(z,low)


def test_gru_replay_is_stateless_and_checkpoint_optimizer_roundtrip():
    cfg=dict(critic_history_length=8,critic_gru_burn_in=2)
    net=HistoryGRUCritic(cfg);z,low=inputs()
    opt=torch.optim.Adam(net.parameters(),lr=3e-5)
    loss=net(z,low).square().mean();loss.backward();opt.step()
    value=net(z,low).detach()
    net(z*2,low) # unrelated episode cannot leave hidden state behind
    torch.testing.assert_close(value,net(z,low))
    buf=io.BytesIO();torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict()),buf);buf.seek(0)
    saved=torch.load(buf,weights_only=False)
    new=HistoryGRUCritic(cfg);new.load_state_dict(saved['model'])
    newopt=torch.optim.Adam(new.parameters());newopt.load_state_dict(saved['optimizer'])
    torch.testing.assert_close(value,new(z,low))
    assert len(newopt.state)==len(opt.state)


def test_gru_short_episode_keeps_current_gradient_and_replay_matches_manual():
    net=HistoryGRUCritic(dict(critic_history_length=8,critic_gru_burn_in=4))
    z,low=inputs();low[:,:-1,-1]=0
    y=net(z,low)
    visual=net.visual(z[:,-1,:1920])
    small=net.low(torch.cat([z[:,-1,1920:],low[:,-1]],-1))
    manual=net.head(net.gru(torch.cat([visual,small],-1),torch.zeros(3,256))).squeeze(-1)
    torch.testing.assert_close(y,manual)
    y.sum().backward();assert z.grad[:,-1].abs().sum()>0
    assert not z.grad[:,:-1].any()


def test_gru_configuration_validation():
    for burn in [-1,8,1.5]:
        with pytest.raises(ValueError):HistoryGRUCritic(dict(critic_history_length=8,critic_gru_burn_in=burn))
