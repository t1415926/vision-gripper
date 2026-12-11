"""Time-limit penalty, no reward after timeout, and rollout-boundary bootstrap."""
import numpy as np
import pytest
from vision_arm.rl.reward import Reward,RewardConfig
from vision_arm.rl.ppo import gae

def test_240_step_timeout_has_one_failure_penalty_and_all_time_costs():
    r=Reward(RewardConfig(c_time=.024));r.reset(.2);parts=[]
    for i in range(240):
        _,p=r.step(.2,.05,np.zeros(7),reason='timeout' if i==239 else None,terminated=False)
        parts.append(p)
    assert sum(p['time'] for p in parts)==pytest.approx(-5.76)
    assert sum(p['failure'] for p in parts)==-2
    assert sum(p['failure']!=0 for p in parts)==1
    assert sum(p['success'] for p in parts)==0
    with pytest.raises(RuntimeError):r.step(.2,.05,np.zeros(7))
    r.reset(.2)
    assert r.step(.2,.05,np.zeros(7))[1]['failure']==0

def test_rollout_boundary_bootstraps_without_terminal_or_cross_rollout_gae():
    a,_=gae([1.],[2.],[10.],[False],[False],[5],.99,.95)
    assert a[0]==pytest.approx(1+.99**5*10-2)
    timeout,_=gae([1.],[2.],[10.],[False],[True],[5],.99,.95)
    assert timeout[0]==pytest.approx(a[0])
    terminal,_=gae([1.],[2.],[10.],[True],[False],[5],.99,.95)
    assert terminal[0]==-1

def test_real_collector_keeps_observation_and_reward_across_updates(monkeypatch,tmp_path):
    """Exercise the production collector loop on CPU with a deterministic fake simulator."""
    import torch
    from types import SimpleNamespace
    import vision_arm.rl.ppo as ppo
    import vision_arm.rl.workers as workers_module
    from vision_arm.rl.collectors import _collector,state_digest,numpy_state
    from scripts import posttrain_spatial_ppo as entry
    real_to=torch.Tensor.to
    def cpu_to(self,*a,**kw):
        if a and str(a[0]).startswith('cuda:'):a=('cpu',)+a[1:]
        if str(kw.get('device','')).startswith('cuda:'):kw['device']='cpu'
        return real_to(self,*a,**kw)
    monkeypatch.setattr(torch.Tensor,'to',cpu_to)
    monkeypatch.setattr(entry,'curriculum_scene',lambda case,stage:dict(case['config']))
    class FakeExpert:
        def __init__(self,*a):self.projection=torch.nn.Linear(1024,960)
        def encode(self,o,k):return torch.zeros(2059),torch.zeros(k,7)
        def close(self):pass
    monkeypatch.setattr(ppo,'ExpertFeatures',FakeExpert)
    class FakeWorkers:
        instance=None
        def __init__(self,*a):FakeWorkers.instance=self;self.n=0;self.reward=0.;self.cuts=0;self.resets=0
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def send(self,i,cmd,payload=None):
            if cmd=='reset':
                self.n=0;self.reward=0.;self.resets+=1;self.answer=SimpleNamespace(step=0)
                assert payload[0]['max_steps']==6
            elif cmd=='step':
                self.n+=1;self.reward-=.024;tr=self.n==6
                info={'parts':{'time':-.024}}
                if tr:info['episode']={'reason':'timeout','steps':6,'reward_parts':{'time':self.reward,'failure':-2},'success':False}
                self.answer=(SimpleNamespace(step=self.n),-.024,False,tr,info)
            elif cmd=='cut':self.cuts+=1;self.answer=None
        def receive(self,i):return self.answer
    monkeypatch.setattr(workers_module,'Workers',FakeWorkers)
    policy=ppo.ResidualPolicy(1);state=numpy_state(policy)
    class Pipe:
        def __init__(self):self.sent=[];self.commands=iter([('collect',dict(version=v,state=state,policy_sha256=state_digest(state),stage=0)) for v in range(3)]+[('close',None)])
        def recv(self):return next(self.commands)
        def send(self,msg):self.sent.append(msg)
        def close(self):pass
    pipe=Pipe();case={'config':{},'family':'tilted'}
    cfg=dict(workers=1,collector_gpus=[0],checkpoint='fake',num_steps=10,noise_seed=1,seed=42,execute_steps=1,rollout_decisions=2,gamma=.99,gae_lambda=.95,reward={},persistent_episodes=True,training_max_steps=6)
    _collector(pipe,0,0,cfg,{'train':[dict(case,family=f) for f in ('tilted','side','geometry','intercept')]},tmp_path)
    assert all(ok for ok,row in pipe.sent),pipe.sent
    shards=[row for ok,row in pipe.sent[1:]]
    assert [s['coverage']['continued_from_previous_steps'] for s in shards]==[[0],[2],[4]]
    assert [len(s['episodes']) for s in shards]==[0,0,1]
    assert shards[-1]['episodes'][0]['reward_parts']['time']==pytest.approx(-.144)
    assert FakeWorkers.instance.cuts==0 and FakeWorkers.instance.resets==2


def test_timeout_terminal_has_no_future_value_even_if_critic_is_large():
    for next_value in (0.,10.,1000000.):
        advantage,returns=gae([-2.024],[3.],[next_value],[True],[False],[1])
        assert returns[0]==pytest.approx(-2.024)
        assert advantage[0]==pytest.approx(-5.024)
    reward=Reward(RewardConfig(c_time=.024));reward.reset(.2)
    _,parts=reward.step(.2,.05,np.zeros(7),reason='timeout',terminated=True)
    assert parts['failure']==-2 and reward.phi==0
