import numpy as np
import pytest
from vision_arm.rl.single_grasp import SingleGrasp,contract
from vision_arm.rl.reward import Reward,RewardConfig
from vision_arm.rl.ppo import gae

def step(g,cmd=1,contact=False,dt=.05):
    return g.step(cmd,dt,bilateral=contact,closed=contact)

def test_empty_closure_terminates_and_reset_clears():
    g=SingleGrasp()
    for _ in range(50):assert step(g,-1) is None
    for _ in range(19):assert step(g) is None
    assert step(g)=='single_grasp_missed'
    assert step(g,contact=True)=='single_grasp_missed'
    g.reset();assert not g.attempted and not g.acquired and g.elapsed==0
    assert step(g,-1) is None

def test_confirmation_transient_and_reopen():
    g=SingleGrasp();assert step(g,contact=True) is None
    assert not g.acquired
    step(g);assert g.contact_s==0
    step(g,contact=True);step(g,contact=True);assert g.acquired
    step(g);step(g);assert g.failure is None
    step(g,contact=True);assert g.loss_s==0
    assert step(g,-1)=='single_grasp_reopened'

def test_loss_and_no_second_attempt():
    g=SingleGrasp();step(g,contact=True);step(g,contact=True)
    step(g);step(g);assert step(g)=='single_grasp_lost'
    assert step(g,contact=True)=='single_grasp_lost'

def test_constant_close_not_multiple_attempts():
    g=SingleGrasp()
    for _ in range(100):assert step(g,contact=True) is None
    assert g.acquired

def test_failure_reward_terminal_no_bootstrap():
    for reason in ('single_grasp_missed','single_grasp_reopened','single_grasp_lost'):
        r=Reward(RewardConfig());r.reset(.2)
        total,parts=r.step(.2,.05,np.zeros(7),reason=reason,terminated=True)
        assert parts['failure']==-10 and parts['success']==0
        _,ret=gae([total],[8],[100],[True],[False],[1]);assert ret[0]==pytest.approx(total)
        with pytest.raises(RuntimeError):r.step(.2,.05,np.zeros(7))

def test_disabled_contract_and_config_validation():
    g=SingleGrasp(dict(enabled=False))
    for _ in range(50):assert step(g) is None
    assert not g.attempted
    assert contract()['version']=='single-grasp-v1'
    with pytest.raises(ValueError):SingleGrasp(dict(close_timeout_s=0))
    with pytest.raises(ValueError):SingleGrasp(dict(loss_tolerance_s=float('nan')))

def test_resume_cannot_silently_change_single_attempt_contract():
    from vision_arm.rl.resume import validate_resume_config
    old=dict(workers=16,rollout_decisions=16)
    with pytest.raises(ValueError):validate_resume_config(old,dict(old,single_grasp=contract()))
    new=dict(old,single_grasp=contract())
    validate_resume_config(new,new)
    with pytest.raises(ValueError):validate_resume_config(new,dict(new,single_grasp=contract(dict(enabled=False))))


def test_locked_execution_and_reset():
    g=SingleGrasp(dict(version='single-grasp-lock-v2',lock_after_close=True))
    assert g.execute(-.1)==-1
    assert g.execute(.001)==1
    assert g.execute(-1)==1 and g.execute(0)==1
    assert g.snapshot()['closure_locked']
    g.reset();assert not g.snapshot()['closure_locked']
    assert g.execute(-1)==-1


def test_locked_miss_and_loss_still_terminal():
    cfg=dict(version='single-grasp-lock-v2',lock_after_close=True)
    g=SingleGrasp(cfg)
    for i in range(20):
        result=g.step(g.execute(1 if i==0 else -1),.05,bilateral=False,closed=False)
    assert result=='single_grasp_missed'
    g.reset()
    for _ in range(2):assert g.step(g.execute(1),.05,bilateral=True,closed=True) is None
    for _ in range(3):result=g.step(g.execute(-1),.05,bilateral=False,closed=True)
    assert result=='single_grasp_lost'


def test_legacy_grasp_execution_is_preserved():
    g=SingleGrasp();assert g.execute(1)==1
    assert g.step(1,.05,bilateral=False,closed=False) is None
    assert g.execute(-1)==-1
    assert g.step(-1,.05,bilateral=False,closed=False)=='single_grasp_reopened'
