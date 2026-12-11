"""Spawned, separately owned simulator processes; no forked EGL/CUDA context."""
import multiprocessing as mp
import os
import traceback

def _worker(pipe,gpu):
    os.environ['MUJOCO_EGL_DEVICE_ID']=str(gpu)
    os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
    from .env import PhysicalEnv
    from .reward import RewardConfig
    env=None
    try:
        while True:
            command,payload=pipe.recv()
            try:
                if command=='close':break
                if command=='reset':
                    scene,folder,reward,*options=payload
                    if env:env.close()
                    env=PhysicalEnv(scene,folder,RewardConfig(**reward),timeout_bootstrap=options[0] if options else True,single_grasp=options[1] if len(options)>1 else None);result=env.reset()
                elif command=='step':result=env.step(payload)
                elif command=='cut':
                    env.cut();result=None
                elif command=='repeat':
                    env.cut();result=env.reset()
                else:raise ValueError(command)
                pipe.send((True,result))
            except Exception:pipe.send((False,traceback.format_exc()))
    except EOFError:pass
    finally:
        if env:env.close()
        pipe.close()

class Workers:
    def __init__(self,count,gpu=0):
        if not 1<=count<=32:raise ValueError('workers must be in [1,32]')
        devices=list(gpu) if isinstance(gpu,(list,tuple)) else [gpu]
        if not devices or any(type(d) is not int or d<0 for d in devices):raise ValueError('GPU assignment')
        self.devices=[devices[i%len(devices)] for i in range(count)]
        self.pipes=[];self.processes=[]
        ctx=mp.get_context('spawn')
        for assigned_gpu in self.devices:
            parent,child=ctx.Pipe();p=ctx.Process(target=_worker,args=(child,assigned_gpu));p.start();child.close()
            self.pipes.append(parent);self.processes.append(p)
    def send(self,index,command,payload=None):self.pipes[index].send((command,payload))
    def receive(self,index):
        if not self.pipes[index].poll(180):raise TimeoutError('Simulation worker stalled')
        ok,result=self.pipes[index].recv()
        if not ok:raise RuntimeError(result)
        return result
    def close(self):
        for pipe in self.pipes:
            try:pipe.send(('close',None))
            except (BrokenPipeError,EOFError):pass
        for p in self.processes:
            p.join(timeout=10)
            if p.is_alive():p.terminate();p.join()
        for pipe in self.pipes:pipe.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
