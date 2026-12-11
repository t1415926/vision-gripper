"""PPO fine-tuning of the original Flow Matching actor, with conditional Gaussian exploration.

The flow base noise is recorded as an exogenous auxiliary random variable. PPO
ratios condition on exactly that same noise; they are NOT an estimate of the
marginal flow density. No learned residual action decoder is used.
"""
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from types import MethodType
from torch.utils.checkpoint import checkpoint
from .ppo import IndependentResidualPolicy

FLOW_VERSION='original-flow-ppo-v1'

def deterministic_pool_to_tokens(encoder,feature_map):
    h,w=feature_map.shape[-2:];g=encoder.grid_size
    if h%g or w%g:raise ValueError('Deterministic pooling requires a divisible feature grid')
    return F.avg_pool2d(feature_map,(h//g,w//g)).flatten(2).transpose(1,2)


class FlowFineTunePolicy(IndependentResidualPolicy):
    def __init__(self,cfg,expert=None):
        super().__init__(cfg['execute_steps'],expert.projection if expert else None)
        from .history_critic import HISTORY_VERSION,GRU_VERSION,HistoryStackCritic,HistoryGRUCritic
        if cfg.get('critic_version')==HISTORY_VERSION:self.critic=HistoryStackCritic(cfg)
        if cfg.get('critic_version')==GRU_VERSION:self.critic=HistoryGRUCritic(cfg)
        from vision_arm.validation.adapters import VisionMaskFlowAdapter
        if expert is None:
            adapter=VisionMaskFlowAdapter()
            adapter.load(dict(checkpoint=cfg['checkpoint'],device=cfg['device'],num_steps=cfg['num_steps']))
        else:adapter=expert.adapter
        # Independent trainable copy; reference expert never changes.
        projection=adapter.policy.model.resnet_encoder.projection
        hooks=projection._forward_pre_hooks;projection._forward_pre_hooks=type(hooks)()
        try:self.flow_policy=copy.deepcopy(adapter.policy).float().eval().requires_grad_(False)
        finally:projection._forward_pre_hooks=hooks
        if expert is None:adapter.close()
        self.projection.requires_grad_(False)
        del self.trunk,self.actor
        model=self.flow_policy.model
        model.resnet_encoder.freeze=False
        model.resnet_encoder.pool_to_tokens=MethodType(deterministic_pool_to_tokens,model.resnet_encoder)
        blocks=cfg.get('vision_unfreeze_blocks',2)
        if not 1<=blocks<=len(model.resnet_encoder.backbone.layer3):raise ValueError('Invalid layer3 tail count')
        for block in list(model.resnet_encoder.backbone.layer3.children())[-blocks:]:block.requires_grad_(True)
        model.resnet_encoder.projection.requires_grad_(True)
        model.action_out_proj.requires_grad_(True)
        tail=cfg.get('flow_unfreeze_layers',1)
        # Action expert uses the existing module list; no architecture replacement.
        self.flow_tail=tail
        layers=model.action_expert.layers
        if not 0<=tail<=len(layers):raise ValueError('Invalid flow decoder tail count')
        for layer in list(layers)[len(layers)-tail:] if tail else []:layer.requires_grad_(True)
        stats=torch.load(cfg['checkpoint']+'/normalization_stats.pt',map_location='cpu',weights_only=True)
        self.register_buffer('state_mean',stats['observation.state']['mean'].float())
        self.register_buffer('state_std',stats['observation.state']['std'].float())
        self.register_buffer('action_mean',stats['action']['mean'].float())
        self.register_buffer('action_std',stats['action']['std'].float())
        self.flow_precision=cfg.get('flow_precision','fp32')
        if self.flow_precision not in ('fp32','bf16'):raise ValueError('Flow precision')
        self.action_distribution_version=cfg.get('action_distribution_version')
        from .action_distribution import VERSION
        if self.action_distribution_version not in (None, VERSION):raise ValueError('Unknown action distribution version')
        if self.action_distribution_version and not cfg.get('single_grasp',{}).get('lock_after_close'):raise ValueError('Binary gripper requires closure lock')
        self.noise_seed=cfg['noise_seed'];self.gradient_checkpointing=cfg.get('flow_gradient_checkpointing',True)
        self.flow_policy.eval()  # fixed BatchNorm and dropout across collectors/learner
    def rollout_state(self):
        trainable={n for n,p in self.named_parameters() if p.requires_grad}
        return {k:v for k,v in self.state_dict().items() if k in trainable or not k.startswith('flow_policy.')}
    def load_rollout_state(self,state):
        expected=set(self.rollout_state())
        if set(state)!=expected:raise ValueError('Flow broadcast parameter contract mismatch')
        self.load_state_dict(state,strict=False)
    def vision_parameters(self):
        return [p for p in self.flow_policy.model.resnet_encoder.parameters() if p.requires_grad]
    def actor_parameters(self):
        visual={id(p) for p in self.vision_parameters()}
        return [self.logstd]+[p for p in self.flow_policy.parameters() if p.requires_grad and id(p) not in visual]
    def train(self,mode=True):
        super().train(mode)
        if hasattr(self,'flow_policy'):self.flow_policy.eval()
        return self
    def forward(self,feature,expert,critic_extra=None,actor_observation=None):
        if critic_extra is None or actor_observation is None:raise ValueError('Flow PPO requires raw observations and critic extras')
        batch={'observation.images.wrist':actor_observation['rgb'].permute(0,3,1,2),
            'observation.target_mask':actor_observation['mask'][:,None].float(),
            'observation.target_mask_valid':torch.ones(len(feature),device=feature.device,dtype=torch.bool),
            'observation.state':(actor_observation['state']-self.state_mean)/(self.state_std+1e-8)}
        image,target,state=self.flow_policy.prepare_observation(batch)
        model=self.flow_policy.model
        noise=actor_observation['flow_noise']
        def denoise(x,t,cache):
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                return checkpoint(lambda a,b:model.denoise_step(a,b,cache),x,t,use_reentrant=False)
            return model.denoise_step(x,t,cache)
        from lerobot.policies.common.flow_matching import FlowConvention,euler_integrate
        # Keep the expert autocast precision and all ten integration steps.
        with torch.autocast(feature.device.type,dtype=torch.bfloat16,enabled=feature.device.type=='cuda' and self.flow_precision=='bf16'):
            condition,valid=model.encode_condition(image,target,state)
            cache=model.build_cache(condition,valid)
            actions=euler_integrate(lambda x,t:denoise(x,t,cache),noise,
                model.config.num_steps,convention=FlowConvention.NOISE_AT_ONE)
        actions=actions[:,:self.k,:7].float()*self.action_std+self.action_mean
        mean=torch.atanh(actions.clamp(-.999,.999))
        dist=torch.distributions.Normal(mean,self.logstd.clamp(-5,-.5).exp().expand_as(mean))
        if self.action_distribution_version:
            from .action_distribution import ExecutedActionDistribution
            if 'gripper_locked' not in actor_observation:raise ValueError('Missing commanded gripper history')
            dist=ExecutedActionDistribution(dist.mean,dist.scale,actor_observation['gripper_locked'],actor_observation.get('execution_mask'))
        value=self.critic_value(feature,critic_extra)
        # Configurable BC anchor in the same bounded action units as the expert.
        return dist,value,actions.clamp(-.999,.999)-expert
    def critic_value(self,feature,extra):
        from .history_critic import HistoryStackCritic,HistoryGRUCritic,history_value
        if isinstance(self.critic,(HistoryStackCritic,HistoryGRUCritic)):return history_value(self,extra)
        with torch.no_grad():
            z=torch.cat([self.projection(feature[...,:1024]),self.projection(feature[...,1024:2048]),feature[...,2048:]],-1)
        return self.critic(torch.cat([z,extra.detach()],-1)).squeeze(-1)
    def act(self,feature,expert,deterministic=False,critic_extra=None,actor_observation=None,return_distribution=False):
        dist,value,_=self(feature,expert,critic_extra,actor_observation)
        latent=dist.mean if deterministic else dist.sample()
        action=dist.actions(latent) if self.action_distribution_version else latent.tanh()
        result=(action,latent,dist.log_prob(latent).sum((-1,-2)),value)
        return (*result,dist) if return_distribution else result
    def observation_batch(self,observations,device):
        shape=(self.flow_policy.config.chunk_size,self.flow_policy.config.max_action_dim)
        return dict(rgb=torch.from_numpy(np.stack([o.rgb for o in observations])).to(device),
            mask=torch.from_numpy(np.stack([o.mask for o in observations])).to(device),
            state=torch.from_numpy(np.stack([o.state for o in observations])).to(device).float(),
            flow_noise=torch.stack([torch.randn(shape,generator=torch.Generator().manual_seed(self.noise_seed+o.step)) for o in observations]).to(device))
