"""Synthetic concurrency and real TensorBoard event-file roundtrip checks."""
import contextlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

def test_expert_threads_order_and_per_device_exclusion(monkeypatch):
    from vision_arm.rl.multigpu import ExpertPool
    monkeypatch.setattr(torch.cuda,'device',lambda index:contextlib.nullcontext())
    active=[0,0];peak=[0,0];global_active=[0];global_peak=[0];lock=threading.Lock()
    class Fake:
        def __init__(self,index):self.index=index
        def encode(self,o,k):
            with lock:
                active[self.index]+=1;peak[self.index]=max(peak[self.index],active[self.index]);global_active[0]+=1;global_peak[0]=max(global_peak[0],global_active[0])
            time.sleep(.02)
            with lock:active[self.index]-=1;global_active[0]-=1
            return torch.tensor([o]),torch.tensor([o+k])
        def close(self):pass
    p=ExpertPool.__new__(ExpertPool);p.devices=[0,1];p.learner='cpu';p.locks=[threading.Lock(),threading.Lock()]
    p.experts=[Fake(0),Fake(1)];p.executor=ThreadPoolExecutor(max_workers=2)
    try:
        result=p.encode_many(list(range(8)),5)
        assert [x[0].item() for x in result]==list(range(8))
        assert [x[1].item() for x in result]==list(range(5,13))
        assert peak==[1,1] and global_peak[0]==2
    finally:p.close()

def test_tensorboard_episode_and_validation_roundtrip(tmp_path):
    from vision_arm.rl.monitor import Monitor
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    m=Monitor(tmp_path,dict(tensorboard=True,seed=42))
    try:
        m.episode(dict(family='side',success=True,steps=100,sim_seconds=5.,tracking_error_m=.01,
            collisions=0,mask_visible_fraction=.8,reason='success',reward_parts=dict(time=-2.,success=20.)),100)
        g=dict(rate=.75,success_mean_seconds=5.,success_mean_steps=100,tracking_error_m=.01,collisions=0,
            errors=0,wilson95=[.3,.95])
        m.validation(dict(groups={'all':g},physical_audit=True),100,0)
    finally:m.close()
    events=EventAccumulator(str(tmp_path/'tensorboard'));events.Reload()
    assert events.Scalars('reward/episode_time')[0].value==-2
    assert events.Scalars('train_rolling_success/side')[0].value==1
    assert events.Scalars('validation/all/rate')[0].value==.75
    assert events.Scalars('validation/physical_audit')[0].value==1


def test_reset_encode_preserves_worker_device_and_fallback():
    from vision_arm.rl.multigpu import encode_one
    class Pool:
        def encode_at(self,index,o,k):return (index,o,k)
        def encode(self,o,k):raise AssertionError('reset lost worker GPU assignment')
    class Single:
        def encode(self,o,k):return (o,k)
    assert encode_one(Pool(),7,'reset-observation',5)==(7,'reset-observation',5)
    assert encode_one(Single(),7,'reset-observation',5)==('reset-observation',5)


def test_multiple_expert_replicas_per_gpu(monkeypatch):
    import vision_arm.rl.multigpu as module
    monkeypatch.setattr(torch.cuda,'device',lambda index:contextlib.nullcontext())
    class Fake:
        def __init__(self,checkpoint,device,*args):self.device=device;self.projection=None;self.adapter=None
        def close(self):pass
    monkeypatch.setattr(module,'ExpertFeatures',Fake)
    pool=module.ExpertPool(dict(inference_gpus=[0,1],device='cpu',expert_replicas_per_gpu=3,
                               checkpoint='unused',num_steps=10,noise_seed=1))
    try:
        assert pool.devices==[0,1,0,1,0,1]
        assert len(pool.experts)==6 and len(pool.locks)==6
        assert len({id(x) for x in pool.experts})==6
    finally:pool.close()
