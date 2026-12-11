"""TensorBoard, machine samples and atomic live run status (simulation only)."""
from collections import deque
import json
import os
import time
import subprocess
import numpy as np

class Monitor:
    def __init__(self,root,cfg):
        self.root=root;self.started=time.monotonic();self.recent=deque(maxlen=200);self.count=0
        self.writer=None
        if cfg.get('tensorboard',False):
            from torch.utils.tensorboard import SummaryWriter
            self.writer=SummaryWriter(str(root/'tensorboard'),flush_secs=10,max_queue=10)
            self.writer.add_text('configuration/json','```json\n'+json.dumps(cfg,indent=2)+'\n```',0)
            self.writer.add_text('configuration/semantics','Synchronous simulation; training rolling success is not held-out validation; entropy is Gaussian arm plus binary gripper entropy for the executed-prefix action version; legacy runs use latent Gaussian entropy.',0)
        self.status('initializing')
    def status(self,state,**kwargs):
        p=self.root/'live-status.json';temp=p.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(state=state,updated_at=time.time(),pid=os.getpid(),elapsed_seconds=time.monotonic()-self.started,**kwargs),allow_nan=False))
        temp.replace(p)
    def scalar(self,name,value,step):
        if self.writer and value is not None and np.isfinite(value):self.writer.add_scalar(name,float(value),step)
    def episode(self,row,step):
        self.recent.append(row);self.count+=1
        for k in ('steps','sim_seconds','tracking_error_m','collisions','mask_visible_fraction'):
            self.scalar('episode/'+k,row.get(k),step)
        for k,v in row['reward_parts'].items():self.scalar('reward/episode_'+k,v,step)
        self.scalar('episode/return',sum(row['reward_parts'].values()),step)
        self.scalar('episode/completed_count',self.count,step)
        self.scalar('episode/rolling_completed_count',len(self.recent),step)
        for key in sorted({k for row in self.recent for k in row['reward_parts']}):
            self.scalar('reward/completed_rolling_mean_'+key,
                np.mean([row['reward_parts'].get(key,0.) for row in self.recent]),step)
        for family in ('all','tilted','side','geometry','intercept'):
            rows=[r for r in self.recent if family=='all' or r['family']==family]
            if rows:self.scalar('train_rolling_success/'+family,np.mean([r['success'] for r in rows]),step)
        for reason in ('single_grasp_missed','single_grasp_reopened','single_grasp_lost','timeout','wrong_target_grasp','actual_target_out_of_bounds','unsafe_collision','excessive_tracking_error'):
            self.scalar('train_rolling_failure/'+reason,np.mean([r['reason']==reason for r in self.recent]),step)
    def update(self,metrics,step,policy,batch,optimizer,parts):
        for k,v in metrics.items():
            if isinstance(v,(float,int,bool)):self.scalar('ppo/'+k,v,step)
        for k,v in parts.items():self.scalar('reward/control_step_mean_'+k,float(np.mean(v)),step)
        self.scalar('optimization/learning_rate',optimizer.param_groups[0]['lr'],step)
        self.scalar('policy/latent_std_mean',policy.logstd.detach().clamp(-5,-.5).exp().mean().item(),step)
        for k in ('value','advantage','return'):
            self.scalar('rollout/'+k+'_mean',batch[k].mean().item(),step)
            self.scalar('rollout/'+k+'_std',batch[k].std(unbiased=False).item(),step)
        if self.writer and metrics['update']%10==0:
            for k in ('value','advantage','return'):self.writer.add_histogram('distribution/'+k,batch[k].detach().cpu(),step)
        try:
            sample=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True,timeout=5)
            with (self.root/'hardware.jsonl').open('a') as f:f.write(json.dumps(dict(step=step,time=time.time(),sample=sample))+'\n')
            for line in sample.splitlines():
                gpu,util,used,total=map(float,line.split(','))
                for k,v in [('utilization_percent',util),('memory_mib',used),('memory_total_mib',total)]:self.scalar(f'hardware/gpu{int(gpu)}/'+k,v,step)
        except (subprocess.SubprocessError,ValueError):pass
        if self.writer:self.writer.flush()
        self.status('training',**metrics)
    def validation(self,report,step,stage):
        self.scalar('curriculum/stage',stage,step)
        for family,g in report['groups'].items():
            for key in ('rate','success_mean_seconds','success_mean_steps','tracking_error_m','collisions','errors'):
                self.scalar(f'validation/{family}/'+key,g.get(key),step)
            if g['wilson95']:
                for label,v in zip(('wilson95_low','wilson95_high'),g['wilson95']):self.scalar(f'validation/{family}/'+label,v,step)
        self.scalar('validation/physical_audit',report['physical_audit'],step)
        if self.writer:self.writer.flush()
    def close(self):
        if self.writer:self.writer.close()
