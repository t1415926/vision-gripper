"""Causal finite-window critic. No simulator truth or persistent neural state."""
from collections import deque
import math
import numpy as np
import torch
from torch import nn

HISTORY_VERSION='independent-history-stack-v1'
GRU_VERSION='independent-history-gru-v1'
HISTORY_VERSIONS=(HISTORY_VERSION,GRU_VERSION)
FEATURE_DIM=2059
LOW_DIM=32
ROW_DIM=FEATURE_DIM+LOW_DIM

def history_settings(cfg):
    length=cfg.get('critic_history_length',4)
    period=cfg.get('critic_history_reference_period',.05)
    clip=cfg.get('critic_history_rate_clip',5.)
    if type(length) is not int or not 1<=length<=32:raise ValueError('critic_history_length')
    if not math.isfinite(period) or period<=0 or not math.isfinite(clip) or clip<=0:raise ValueError('history normalization')
    return length,period,clip

class ObservationHistory:
    def __init__(self,cfg,horizon):
        self.length,self.period,self.rate_clip=history_settings(cfg)
        self.horizon=horizon
        if horizon<=0:raise ValueError('horizon')
        self.reset()
    def reset(self):
        self.rows=deque(maxlen=self.length);self.previous=None;self.missing=0.;self.packed=None
    def push(self,observation,feature,last_executed_action=None):
        from .ppo import critic_observation
        feature=np.asarray(feature.detach().cpu() if torch.is_tensor(feature) else feature,dtype=np.float32)
        if feature.shape!=(FEATURE_DIM,) or not np.isfinite(feature).all():raise ValueError('history feature')
        step=int(observation.step);now=float(observation.sim_time)
        if self.previous is not None and step==self.previous['step']:
            if now!=self.previous['time']:raise ValueError('Same step with different time')
            return self.packed.copy()
        if self.previous is not None and step<self.previous['step']:raise ValueError('History requires explicit episode reset')
        geom=critic_observation(observation,self.horizon).numpy()
        state=feature[2048:2057].copy()
        action=np.zeros(7,np.float32) if last_executed_action is None else np.asarray(last_executed_action,dtype=np.float32)
        if action.shape!=(7,) or not np.isfinite(action).all() or (np.abs(action)>1).any():raise ValueError('executed action')
        delta_state=np.zeros(9,np.float32);delta_mask=np.zeros(5,np.float32);pair=0.;dt=0.
        if self.previous is not None:
            prev=self.previous;dt=now-prev['time']
            if not math.isfinite(dt) or dt<=0:raise ValueError('Positive actual observation time delta required')
            units=dt/self.period
            delta_state=np.clip((state-prev['state'])/units,-self.rate_clip,self.rate_clip)
            if geom[5] and prev['geom'][5]:
                delta_mask=np.clip((geom[:5]-prev['geom'][:5])/units,-self.rate_clip,self.rate_clip);pair=1.
        self.missing=0. if geom[5] else self.missing+dt
        low=np.r_[geom,delta_state,delta_mask,pair,self.missing/(self.horizon*self.period),
                  action if self.previous is not None else np.zeros(7),dt/self.period,1.].astype(np.float32)
        assert low.shape==(LOW_DIM,)
        self.rows.append(np.r_[feature,low].astype(np.float32))
        packed=np.zeros((self.length,ROW_DIM),np.float32)
        packed[-len(self.rows):]=np.stack(self.rows)
        self.packed=packed.reshape(-1)
        self.previous=dict(step=step,time=now,state=state,geom=geom.copy())
        return self.packed.copy()

class HistoryStackCritic(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.length,_,_=history_settings(cfg)
        self.visual=nn.Sequential(nn.LayerNorm(1920),nn.Linear(1920,256),nn.SiLU())
        # Nine state dimensions + two existing mask scalars + 32 history descriptors.
        self.low=nn.Sequential(nn.LayerNorm(43),nn.Linear(43,64),nn.SiLU())
        self.head=nn.Sequential(nn.LayerNorm(self.length*320),nn.Linear(self.length*320,256),nn.SiLU(),
                                nn.Linear(256,128),nn.SiLU(),nn.Linear(128,1))
    def forward(self,projected,low):
        if projected.shape[-2:]!=(self.length,1931) or low.shape[-2:]!=(self.length,LOW_DIM):raise ValueError('History tensor shape')
        valid=low[...,-1:]
        visual=self.visual(projected[...,:1920])*valid
        small=self.low(torch.cat([projected[...,1920:],low],-1))*valid
        return self.head(torch.cat([visual,small],-1).flatten(-2)).squeeze(-1)

class HistoryGRUCritic(nn.Module):
    """Replayed causal window; zero hidden state, masked padding, detached burn-in.

    Each example contains a complete ordered window, never individual shuffled
    recurrent timesteps. The last valid row always receives a training gradient.
    """
    def __init__(self,cfg):
        super().__init__();self.length,_,_=history_settings(cfg)
        self.burn_in=cfg.get('critic_gru_burn_in',4)
        if type(self.burn_in) is not int or not 0<=self.burn_in<self.length:
            raise ValueError('critic_gru_burn_in must be in [0, history_length)')
        self.visual=nn.Sequential(nn.LayerNorm(1920),nn.Linear(1920,256),nn.SiLU())
        self.low=nn.Sequential(nn.LayerNorm(43),nn.Linear(43,64),nn.SiLU())
        self.gru=nn.GRUCell(320,256)
        self.head=nn.Sequential(nn.Linear(256,128),nn.SiLU(),nn.Linear(128,1))
    def forward(self,projected,low):
        if projected.shape[-2:]!=(self.length,1931) or low.shape[-2:]!=(self.length,LOW_DIM):
            raise ValueError('History tensor shape')
        shape=projected.shape[:-2]
        projected=projected.reshape(-1,self.length,1931)
        low=low.reshape(-1,self.length,LOW_DIM)
        valid=low[...,-1]>0
        if not bool(valid.any(1).all()):raise ValueError('GRU history needs a valid current observation')
        if bool((valid[:,:-1]&~valid[:,1:]).any()):raise ValueError('History must be left padded')
        visual=self.visual(projected[...,:1920])
        small=self.low(torch.cat([projected[...,1920:],low],-1))
        x=torch.cat([visual,small],-1)
        # Detach only the earliest valid prefix. No stale rollout hidden state.
        burn_count=(valid.sum(1)-1).clamp(min=0,max=self.burn_in)
        burn=valid & (valid.long().cumsum(1)<=burn_count[:,None])
        h=x.new_zeros((len(x),256))
        for t in range(self.length):
            xt=torch.where(burn[:,t,None],x[:,t].detach(),x[:,t])
            nxt=self.gru(xt,h)
            nxt=torch.where(burn[:,t,None],nxt.detach(),nxt)
            h=torch.where(valid[:,t,None],nxt,h)
        return self.head(h).squeeze(-1).reshape(shape)

def history_value(policy,extra):
    critic=policy.critic
    if extra.shape[-1]!=critic.length*ROW_DIM:raise ValueError('Packed causal history length mismatch')
    rows=extra.detach().reshape(*extra.shape[:-1],critic.length,ROW_DIM)
    feature=rows[...,:FEATURE_DIM];low=rows[...,FEATURE_DIM:]
    with torch.no_grad():
        projected=torch.cat([policy.projection(feature[...,:1024]),policy.projection(feature[...,1024:2048]),feature[...,2048:]],-1)
    return critic(projected,low)
