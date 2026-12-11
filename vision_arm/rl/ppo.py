"""Frozen expert plus trainable residual, exact latent likelihood and SMDP GAE."""
import copy
import numpy as np
import torch
from torch import nn
from .action_distribution import actor_inputs
from torch.nn import functional as F

class ExpertFeatures:
    def __init__(self, checkpoint, device, num_steps=10, noise_seed=100000):
        from vision_arm.validation.adapters import VisionMaskFlowAdapter
        self.adapter=VisionMaskFlowAdapter()
        self.adapter.load(dict(adapter='vision_mask_flow',checkpoint=checkpoint,device=device,num_steps=num_steps))
        self.adapter.policy.eval().requires_grad_(False)
        self.device=device;self.seed=noise_seed;self.tokens=None
        projection=self.adapter.policy.model.resnet_encoder.projection
        self.hook=projection.register_forward_pre_hook(self.capture)
        self.projection=nn.Linear(projection.in_features,projection.out_features,bias=projection.bias is not None).to(device).float()
        self.projection.load_state_dict({k:v.detach().float() for k,v in projection.state_dict().items()})
        stats=torch.load(checkpoint+'/normalization_stats.pt',map_location='cpu',weights_only=True)
        self.state_mean=stats['observation.state']['mean'] if 'observation.state' in stats else None
        self.stats=stats
    def capture(self,module,args): self.tokens=args[0].detach().float().clone()
    def encode(self,o,k):
        a,_=self.adapter.predict(o,self.seed+o.step)
        tokens=self.tokens[0]
        # All features derive exclusively from the wrist image, mask and arm state.
        mask=torch.as_tensor(o.mask.copy(),device=self.device).float()[None,None]
        size=int(tokens.shape[0]**.5)
        weights=F.adaptive_avg_pool2d(mask,(size,size)).flatten()
        weighted=(tokens*weights[:,None]).sum(0)/weights.sum().clamp_min(1)
        # Shared preprocessor supplies the exact expert state normalization.
        raw={'observation.images.wrist':torch.from_numpy(o.rgb.copy()).permute(2,0,1),
             'observation.target_mask':torch.from_numpy(o.mask[None].copy()).float(),
             'observation.target_mask_valid':torch.tensor(True),'observation.state':torch.from_numpy(o.state.copy())}
        state=self.adapter.pre(raw)['observation.state'][0,:9].float()
        extras=torch.cat([state,weights.mean()[None],(weights.sum()>0).float()[None]])
        feature=torch.cat([tokens.mean(0),weighted,extras]).detach().clone()
        # Runner clips translations and takes sign of the gripper at execution.
        return feature,torch.as_tensor(np.clip(a[:k],-.999,.999).copy(),device=self.device).float()
    def close(self): self.hook.remove();self.adapter.close()

class ResidualPolicy(nn.Module):
    def __init__(self,k=5,projection=None,hidden=128):
        super().__init__();self.k=k
        self.projection=copy.deepcopy(projection) if projection is not None else nn.Linear(1024,960)
        self.projection.requires_grad_(False)
        self.trunk=nn.Sequential(nn.LayerNorm(1931),nn.Linear(1931,hidden),nn.Tanh())
        self.actor=nn.Linear(hidden,k*7);nn.init.zeros_(self.actor.weight);nn.init.zeros_(self.actor.bias)
        self.critic=nn.Linear(hidden,1);self.logstd=nn.Parameter(torch.full((k,7),-2.5))
    def forward(self,feature,expert):
        z=torch.cat([self.projection(feature[...,:1024]),self.projection(feature[...,1024:2048]),feature[...,2048:]],-1)
        z=self.trunk(z);residual=self.actor(z).reshape(-1,self.k,7)
        mean=torch.atanh(expert.clamp(-.999,.999))+residual
        std=self.logstd.clamp(-5,-.5).exp().expand_as(mean)
        return torch.distributions.Normal(mean,std),self.critic(z).squeeze(-1),residual
    def act(self,feature,expert,deterministic=False):
        dist,value,_=self(feature,expert);latent=dist.mean if deterministic else dist.sample()
        # Latent is the stochastic policy action. Environment maps tanh and gripper sign.
        return latent.tanh(),latent,dist.log_prob(latent).sum((-1,-2)),value


def gae(reward,value,next_value,terminated,truncated,duration,gamma=.99,lam=.95):
    """next_value is measured BEFORE reset, including the last timeout observation."""
    r,v,nv=map(lambda a:np.asarray(a,float),(reward,value,next_value))
    term,trunc=map(lambda a:np.asarray(a,bool),(terminated,truncated));k=np.asarray(duration)
    adv=np.zeros_like(r);carry=0.
    for i in range(len(r)-1,-1,-1):
        discount=gamma**k[i]
        delta=r[i]+discount*(not term[i])*nv[i]-v[i]
        carry=delta+discount*lam**k[i]*(not (term[i] or trunc[i]))*carry
        adv[i]=carry
    return adv,adv+v


def legacy_update(policy,optimizer,batch,cfg):
    f,e,z,oldlog,vold,adv,returns=[batch[k] for k in ('feature','expert','latent','logp','value','advantage','return')]
    adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-6)
    metrics=[]
    for epoch in range(cfg['epochs']):
        stop=False
        for ids in torch.randperm(len(f),device=f.device).split(cfg['minibatch']):
            dist,v,residual=policy(f[ids],e[ids]);logp=dist.log_prob(z[ids]).sum((-1,-2))
            logratio=logp-oldlog[ids];ratio=logratio.exp()
            loss_pi=-torch.minimum(ratio*adv[ids],ratio.clamp(1-cfg['clip'],1+cfg['clip'])*adv[ids]).mean()
            loss_v=.5*(v-returns[ids]).square().mean()
            # Latent Gaussian entropy is explicitly labelled; sign/tanh action entropy differs.
            entropy=dist.entropy().sum((-1,-2)).mean()
            bc=residual.square().mean()
            loss=loss_pi+cfg['value_coef']*loss_v-cfg['entropy_coef']*entropy+cfg['bc_coef']*bc
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite PPO loss')
            optimizer.zero_grad();loss.backward();norm=nn.utils.clip_grad_norm_(policy.parameters(),cfg['max_grad_norm'])
            if not torch.isfinite(norm): raise FloatingPointError('Nonfinite PPO gradient')
            optimizer.step()
            kl=((ratio-1)-logratio).mean()
            m=dict(policy_loss=loss_pi.item(),value_loss=loss_v.item(),latent_entropy=entropy.item(),
                bc_loss=bc.item(),kl=kl.item(),clip_fraction=((ratio-1).abs()>cfg['clip']).float().mean().item(),grad_norm=norm.item())
            metrics.append(m)
            if kl.item()>cfg['target_kl']:stop=True;break
        if stop:break
    return {k:float(np.mean([m[k] for m in metrics])) for k in metrics[0]}


CRITIC_VERSION = 'independent-mask-time-v1'

def critic_observation(observation, horizon, device=None):
    """Observable mask geometry and clock ONLY; never accepts simulator truth.

    Layout: centroid x/y, bounding width/height, visible fraction, visibility,
    remaining fraction. Coordinates normalized to [0,1]; empty masks use zeros.
    """
    if horizon <= 0: raise ValueError('Positive episode horizon required')
    mask=np.asarray(observation.mask)>0
    if mask.ndim!=2: raise ValueError('Expected a 2D target mask')
    h,w=mask.shape;ys,xs=np.nonzero(mask)
    geom=[float((xs.mean()+.5)/w),float((ys.mean()+.5)/h),
          float((xs.max()-xs.min()+1)/w),float((ys.max()-ys.min()+1)/h),
          float(mask.mean()),1.] if len(xs) else [0.]*6
    return torch.tensor(geom+[float(np.clip(1-observation.step/horizon,0,1))],device=device,dtype=torch.float32)

class IndependentResidualPolicy(ResidualPolicy):
    """Actor layout unchanged. Critic has private layers and detached visual inputs."""
    def __init__(self,k=5,projection=None,hidden=128):
        super().__init__(k,projection,hidden)
        self.critic=nn.Sequential(nn.LayerNorm(1938),nn.Linear(1938,256),nn.Tanh(),
                                  nn.Linear(256,256),nn.Tanh(),nn.Linear(256,1))
    def forward(self,feature,expert,critic_extra=None):
        if critic_extra is None or critic_extra.shape!=(*feature.shape[:-1],7):
            raise ValueError('Independent critic requires seven observable mask/time inputs')
        z=torch.cat([self.projection(feature[...,:1024]),self.projection(feature[...,1024:2048]),feature[...,2048:]],-1)
        residual=self.actor(self.trunk(z)).reshape(-1,self.k,7)
        mean=torch.atanh(expert.clamp(-.999,.999))+residual
        dist=torch.distributions.Normal(mean,self.logstd.clamp(-5,-.5).exp().expand_as(mean))
        value=self.critic(torch.cat([z.detach(),critic_extra.detach()],-1)).squeeze(-1)
        return dist,value,residual
    def act(self,feature,expert,deterministic=False,critic_extra=None):
        dist,value,_=self(feature,expert,critic_extra);latent=dist.mean if deterministic else dist.sample()
        return latent.tanh(),latent,dist.log_prob(latent).sum((-1,-2)),value
    def actor_parameters(self):
        return list(self.trunk.parameters())+list(self.actor.parameters())+[self.logstd]


def policy_from_config(cfg,projection=None,expert=None):
    if cfg.get('actor_version') not in (None,'original-flow-ppo-v1'):
        raise ValueError('Unknown actor version')
    if cfg.get('actor_version')=='original-flow-ppo-v1':
        from .history_critic import HISTORY_VERSIONS
        if cfg.get('critic_version') not in (CRITIC_VERSION,*HISTORY_VERSIONS):raise ValueError('Flow fine-tune requires independent critic')
        from .flow_policy import FlowFineTunePolicy
        return FlowFineTunePolicy(cfg,expert)
    version=cfg.get('critic_version','legacy-shared-v1')
    if version not in ('legacy-shared-v1',CRITIC_VERSION):raise ValueError('Unknown critic version: '+version)
    cls=IndependentResidualPolicy if version==CRITIC_VERSION else ResidualPolicy
    return cls(cfg['execute_steps'],projection)

class SplitOptimizer:
    def __init__(self,policy,cfg):
        self.actor=torch.optim.Adam(policy.actor_parameters(),lr=cfg['learning_rate'])
        self.vision=torch.optim.Adam(policy.vision_parameters() if hasattr(policy,'vision_parameters') else policy.projection.parameters(),lr=cfg.get('vision_learning_rate',1e-6))
        self.critic=torch.optim.Adam(policy.critic.parameters(),lr=cfg.get('critic_learning_rate',cfg['learning_rate']))
    @property
    def param_groups(self):return self.actor.param_groups+self.vision.param_groups+self.critic.param_groups
    def state_dict(self):return dict(version=CRITIC_VERSION,actor=self.actor.state_dict(),vision=self.vision.state_dict(),critic=self.critic.state_dict())
    def load_state_dict(self,state):
        if state['version']!=CRITIC_VERSION:raise ValueError('Optimizer version mismatch')
        self.actor.load_state_dict(state['actor']);self.vision.load_state_dict(state['vision']);self.critic.load_state_dict(state['critic'])

def optimizer_from_config(policy,cfg):
    if isinstance(policy,IndependentResidualPolicy):return SplitOptimizer(policy,cfg)
    return torch.optim.Adam(policy.parameters(),lr=cfg['learning_rate'])


def value_diagnostics(values,returns,prefix='value'):
    v=values.detach().float();r=returns.detach().float();err=v-r
    rv=r.var(unbiased=False);vv=v.var(unbiased=False)
    corr=((v-v.mean())*(r-r.mean())).mean()/(rv*vv).sqrt().clamp_min(1e-8)
    return {prefix+'_explained_variance':float(1-err.var(unbiased=False)/rv.clamp_min(1e-8)),
        prefix+'_correlation':float(corr),prefix+'_prediction_std':float(vv.sqrt()),
        prefix+'_target_std':float(rv.sqrt()),prefix+'_rmse':float(err.square().mean().sqrt()),
        prefix+'_count':len(v),prefix+'_target_variance_degenerate':bool(rv<1e-8)}


def fit_critic(policy,optimizer,batch,cfg):
    f,extra,returns=batch['feature'],batch['critic_extra'],batch['return']
    critic_metrics=[]
    for epoch in range(cfg.get('critic_epochs',cfg['epochs'])):
        for ids in torch.randperm(len(f),device=f.device).split(cfg.get('critic_minibatch',cfg['minibatch'])):
            if hasattr(policy,'critic_value'):v=policy.critic_value(f[ids],extra[ids])
            else:
                with torch.no_grad():zz=torch.cat([policy.projection(f[ids,:1024]),policy.projection(f[ids,1024:2048]),f[ids,2048:]],-1)
                v=policy.critic(torch.cat([zz,extra[ids].detach()],-1)).squeeze(-1)
            loss_v=.5*(v-returns[ids]).square().mean()
            if not torch.isfinite(loss_v):raise FloatingPointError('Nonfinite critic loss')
            optimizer.critic.zero_grad();(cfg['value_coef']*loss_v).backward()
            limit=cfg.get('critic_max_grad_norm',cfg['max_grad_norm'])
            norm=nn.utils.clip_grad_norm_(policy.critic.parameters(),limit)
            if not torch.isfinite(norm):raise FloatingPointError('Nonfinite critic gradient')
            optimizer.critic.step();
            critic_metrics.append(dict(value_loss=loss_v.item(),critic_grad_norm=norm.item(),critic_gradient_clipped=float(norm>limit)))
    return critic_metrics


def update(policy,optimizer,batch,cfg):
    if not isinstance(policy,IndependentResidualPolicy):return legacy_update(policy,optimizer,batch,cfg)
    f,e,z,oldlog,adv,returns=[batch[k] for k in ('feature','expert','latent','logp','advantage','return')]
    extra=batch['critic_extra'];collected_returns=returns
    metrics=value_diagnostics(batch['value'],returns,'value_before');actor_metrics=[];critic_metrics=[]
    from .history_critic import HISTORY_VERSIONS
    history_mode=cfg.get('critic_version') in HISTORY_VERSIONS
    if history_mode:
        critic_metrics=fit_critic(policy,optimizer,batch,cfg)
        from .history_training import refreshed_gae
        fresh,diagnostics=refreshed_gae(policy,batch,cfg)
        adv,returns=fresh['advantage'],fresh['return']
        batch['advantage']=adv;batch['return']=returns
        metrics.update(diagnostics)
    adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-6)
    actor_stopped=False;actor_updates=0;critic_updates=0;observed_kl=0.
    # Accumulate sample-weighted gradients; new runs use a separately sampled analytic KL guard.
    micro=cfg['minibatch'];effective=cfg.get('actor_effective_batch',micro)
    if micro<1 or effective<micro or effective%micro:
        raise ValueError('actor_effective_batch must be a positive multiple of minibatch')
    actor_samples=0;kl_checks=[];discarded=0
    analytic=cfg.get('kl_estimator')=='analytic-executed-prefix-v1'
    if getattr(policy,'action_distribution_version',None) and not analytic:
        raise ValueError('Executed action training requires matching analytic KL estimator')
    guard_reports=[]
    if analytic:
        count=min(len(f),cfg['kl_check_batch'])
        interval=cfg.get('kl_check_interval',1)
        if count<1 or interval<1:raise ValueError('Positive KL check batch and interval required')
        check_ids=torch.linspace(0,len(f)-1,count,device=f.device).long()
        from .kl_guard import check as check_kl
    def guard():
        report=check_kl(policy,batch,check_ids,micro)
        guard_reports.append(report);kl_checks.append(report['mean'])
        return report['mean']
    for epoch in range(cfg['epochs']):
        if actor_stopped:break
        for group in torch.randperm(len(f),device=f.device).split(effective):
            if analytic and actor_updates%interval==0:
                current_kl=guard();observed_kl=max(observed_kl,current_kl)
                if current_kl>cfg['target_kl']:
                    actor_stopped=True;break
            optimizer.actor.zero_grad();optimizer.vision.zero_grad();pending=[]
            for ids in group.split(micro):
                kw={'actor_observation':actor_inputs(batch,ids)} if 'actor_rgb' in batch else {}
                dist,_,residual=policy(f[ids],e[ids],extra[ids],**kw)
                logratio=dist.log_prob(z[ids]).sum((-1,-2))-oldlog[ids];ratio=logratio.exp()
                kl=((ratio-1)-logratio).mean()
                if not torch.isfinite(kl):raise FloatingPointError('Nonfinite actor KL')
                if not analytic:
                    observed_kl=max(observed_kl,kl.item());kl_checks.append(kl.item())
                if not analytic and kl.item()>cfg['target_kl']:
                    actor_stopped=True;discarded+=sum(n for n,m in pending)
                    optimizer.actor.zero_grad();optimizer.vision.zero_grad();break
                pi=-torch.minimum(ratio*adv[ids],ratio.clamp(1-cfg['clip'],1+cfg['clip'])*adv[ids]).mean()
                entropy=dist.entropy().sum((-1,-2)).mean();bc=residual.square().mean()
                loss=pi-cfg['entropy_coef']*entropy+cfg['bc_coef']*bc
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite actor loss')
                (loss*(len(ids)/len(group))).backward()
                pending.append((len(ids),dict(policy_loss=pi.item(),latent_entropy=entropy.item(),bc_loss=bc.item(),
                    kl=kl.item(),clip_fraction=((ratio-1).abs()>cfg['clip']).float().mean().item())))
            if actor_stopped:break
            norm=nn.utils.clip_grad_norm_(policy.actor_parameters(),cfg['max_grad_norm'])
            vision_norm=nn.utils.clip_grad_norm_(policy.vision_parameters() if hasattr(policy,'vision_parameters') else policy.projection.parameters(),cfg.get('vision_max_grad_norm',.1))
            if not torch.isfinite(norm) or not torch.isfinite(vision_norm):raise FloatingPointError('Nonfinite actor/vision gradient')
            optimizer.actor.step();optimizer.vision.step();actor_updates+=1;actor_samples+=len(group)
            summary={key:sum(n*m[key] for n,m in pending)/len(group) for key in pending[0][1]}
            summary.update(actor_grad_norm=norm.item(),actor_gradient_clipped=float(norm>cfg['max_grad_norm']),
                vision_grad_norm=vision_norm.item(),vision_gradient_clipped=float(vision_norm>cfg.get('vision_max_grad_norm',.1)))
            actor_metrics.append(summary)
    if analytic and not actor_stopped:
        final_kl=guard();observed_kl=max(observed_kl,final_kl)
        actor_stopped=final_kl>cfg['target_kl']
    if guard_reports:
        last=guard_reports[-1]
        metrics.update(actor_guard_kl_mean=last['mean'],actor_guard_kl_p95=last['p95'],
            actor_guard_kl_max=last['maximum'],actor_guard_arm_kl=last['arm_mean'],
            actor_guard_gripper_kl=last['gripper_mean'],kl_check_interval=interval,
            analytic_kl_estimator=True)
    metrics.update(actor_effective_batch=effective,actor_microbatch=micro,kl_check_batch=cfg['kl_check_batch'] if analytic else micro,
        actor_samples_updated=actor_samples,actor_planned_updates=cfg['epochs']*((len(f)+effective-1)//effective),
        actor_discarded_accumulation_samples=discarded,actor_kl_check_count=len(kl_checks),
        actor_kl_check_mean=float(np.mean(kl_checks)) if kl_checks else 0.,
        actor_kl_check_p95=float(np.quantile(kl_checks,.95)) if kl_checks else 0.)
    if not history_mode:critic_metrics=fit_critic(policy,optimizer,batch,cfg)
    critic_updates=len(critic_metrics)
    # Keep all expected dashboard keys even when KL rejects every actor minibatch.
    defaults=('policy_loss','latent_entropy','bc_loss','kl','clip_fraction','actor_grad_norm','actor_gradient_clipped','vision_grad_norm','vision_gradient_clipped')
    metrics.update({key:float(np.mean([m[key] for m in actor_metrics])) if actor_metrics else 0. for key in defaults})
    for key in critic_metrics[0]:metrics[key]=float(np.mean([m[key] for m in critic_metrics]))
    with torch.no_grad():
        predictions=[]
        for ids in torch.arange(len(f),device=f.device).split(cfg['minibatch']):
            kw={'actor_observation':actor_inputs(batch,ids)} if 'actor_rgb' in batch else {}
            # Critic-only diagnostics avoid another full flow integration.
            if hasattr(policy,'critic_value'):
                predictions.append(policy.critic_value(f[ids],extra[ids]))
            else:predictions.append(policy(f[ids],e[ids],extra[ids],**kw)[1])
        post=torch.cat(predictions)
    metrics.update(value_diagnostics(post,collected_returns,'value_after'))
    # Outcome labels only diagnose transitions with an observed terminal event.
    # Ongoing/censored episodes are never silently classified as failures.
    if 'outcome' in batch:
        for label,name in ((1,'success'),(2,'failure'),(3,'timeout')):
            selected=batch['outcome']==label;metrics['value_'+name+'_count']=int(selected.sum())
            if selected.any():metrics.update(value_diagnostics(post[selected],returns[selected],'value_'+name))
    metrics.update(actor_observed_max_kl=observed_kl,actor_updates=actor_updates,critic_updates=critic_updates,actor_kl_stopped=actor_stopped,
        actor_learning_rate=optimizer.actor.param_groups[0]['lr'],vision_learning_rate=optimizer.vision.param_groups[0]['lr'],
        critic_learning_rate=optimizer.critic.param_groups[0]['lr'])
    return metrics
