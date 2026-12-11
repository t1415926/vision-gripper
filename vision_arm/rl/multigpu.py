"""Four-device frozen expert inference, centralized on-policy PPO learner.

Thread-local model/stream per device. Simulator ownership remains process-local.
"""
from concurrent.futures import ThreadPoolExecutor
import threading
import torch
from .ppo import ExpertFeatures

class ExpertPool:
    def __init__(self,cfg):
        self.devices=cfg['inference_gpus'];self.learner=cfg['device']
        if not self.devices or len(set(self.devices))!=len(self.devices):raise ValueError('Distinct inference GPU indices required')
        self.devices=self.devices*cfg.get('expert_replicas_per_gpu',1)
        self.experts=[];self.locks=[];self.executor=None
        try:
            for gpu in self.devices:
                with torch.cuda.device(gpu):
                    self.experts.append(ExpertFeatures(cfg['checkpoint'],f'cuda:{gpu}',cfg['num_steps'],cfg['noise_seed']))
                self.locks.append(threading.Lock())
            self.executor=ThreadPoolExecutor(max_workers=len(self.devices),thread_name_prefix='expert-gpu')
        except BaseException:
            self.close();raise
        self.projection=self.experts[0].projection
        self.adapter=self.experts[0].adapter
    def _encode(self,index,o,k):
        slot=index%len(self.devices)
        with self.locks[slot],torch.cuda.device(self.devices[slot]):
            f,a=self.experts[slot].encode(o,k)
            return f.to(self.learner),a.to(self.learner)
    def encode(self,o,k):return self._encode(0,o,k)
    def encode_at(self,index,o,k):return self._encode(index,o,k)
    def encode_many(self,observations,k):
        futures=[self.executor.submit(self._encode,i,o,k) for i,o in enumerate(observations)]
        return [future.result() for future in futures]
    def close(self):
        if self.executor:self.executor.shutdown(wait=True)
        for expert in self.experts:expert.close()
        self.experts=[]

def encode_many(expert,observations,k):
    if hasattr(expert,'encode_many'):return expert.encode_many(observations,k)
    return [expert.encode(o,k) for o in observations]

def encode_one(expert,index,o,k):
    if hasattr(expert,'encode_at'):return expert.encode_at(index,o,k)
    return expert.encode(o,k)
