"""Recompute causal values and stream-local GAE after critic fitting, before actor."""
import numpy as np
import torch

def refreshed_gae(policy,batch,cfg):
    from .ppo import gae,value_diagnostics
    required=('reward','duration','terminated','truncated','stream','next_feature','next_critic_extra')
    if any(k not in batch for k in required):raise ValueError('History critic needs temporal rollout fields')
    with torch.no_grad():
        ids=torch.arange(len(batch['feature']),device=batch['feature'].device)
        def values(feature,extra):
            return torch.cat([policy.critic_value(feature[i],extra[i]) for i in ids.split(cfg.get('critic_minibatch',32))])
        current=values(batch['feature'],batch['critic_extra']);nxt=values(batch['next_feature'],batch['next_critic_extra'])
    a=np.zeros(len(ids),np.float32);r=np.zeros_like(a)
    data={k:batch[k].detach().cpu().numpy() for k in ('reward','duration','terminated','truncated','stream')}
    v=current.cpu().numpy();nv=nxt.cpu().numpy()
    for stream in np.unique(data['stream']):
        selected=np.flatnonzero(data['stream']==stream)
        aa,rr=gae(data['reward'][selected],v[selected],nv[selected],data['terminated'][selected],
            data['truncated'][selected],data['duration'][selected],cfg['gamma'],cfg['gae_lambda'])
        a[selected]=aa;r[selected]=rr
    ret=torch.from_numpy(r).to(current.device);adv=torch.from_numpy(a).to(current.device)
    metrics=value_diagnostics(current,ret,'value_refreshed')
    metrics.update(advantage_refresh_mean_abs_change=float((adv-batch['advantage']).abs().mean()),
                   critic_fitted_before_actor=True,old_logp_preserved=True)
    return dict(advantage=adv,**{'return':ret}),metrics
