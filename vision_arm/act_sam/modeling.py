"""ACT CVAE mechanism adapted from tonyzhaozh/act (MIT; ACT_LICENSE).
Reference commit 742c753c0d4a5d87076c8f69e5628c79a8cc5488:
detr/models/detr_vae.py, transformer.py and policy.py.
Legacy mode retains spatial condition memory; official_joint uses the original joint transformer.
No second spatial encoding, decoder state token, K/V adapter or is_pad head.
"""
from pathlib import Path
import dataclasses
import math
import torch
from torch import nn
from safetensors.torch import load_file
from lerobot.policies.pretrained import PreTrainedPolicy
from vision_arm.vision_mask_flow.modeling import VisionMaskFlowModel, VisionMaskFlowPolicy, ResNetSpatialEncoder
from vision_arm.vision_mask_flow.conditioning import ConditionEncoder
from vision_arm.smolvla.spatial_mask import SamStyleMaskFusion, ACTThreeWayVisualFusion
from .configuration import ACTSamConfig

class PosteriorLayer(nn.Module):
    def __init__(self,c):
        super().__init__();d=c.act_hidden_size
        self.attn=nn.MultiheadAttention(d,c.act_heads,dropout=c.act_dropout,batch_first=True)
        self.ff=nn.Sequential(nn.Linear(d,c.act_ffn),nn.ReLU(),nn.Dropout(c.act_dropout),nn.Linear(c.act_ffn,d))
        self.norm1=nn.LayerNorm(d);self.norm2=nn.LayerNorm(d);self.drop=nn.Dropout(c.act_dropout)
    def forward(self,x,pos,pad):
        q=x+pos
        x=self.norm1(x+self.drop(self.attn(q,q,x,key_padding_mask=pad,need_weights=False)[0]))
        return self.norm2(x+self.drop(self.ff(x)))

class DecoderLayer(nn.Module):
    def __init__(self,c):
        super().__init__();d=c.act_hidden_size
        self.self_attn=nn.MultiheadAttention(d,c.act_heads,dropout=c.act_dropout,batch_first=True)
        self.cross_attn=nn.MultiheadAttention(d,c.act_heads,dropout=c.act_dropout,batch_first=True)
        self.ff=nn.Sequential(nn.Linear(d,c.act_ffn),nn.ReLU(),nn.Dropout(c.act_dropout),nn.Linear(c.act_ffn,d))
        self.norms=nn.ModuleList([nn.LayerNorm(d) for _ in range(3)]);self.drop=nn.Dropout(c.act_dropout)
    def forward(self,x,query,memory,valid):
        q=x+query
        x=self.norms[0](x+self.drop(self.self_attn(q,q,x,need_weights=False)[0]))
        x=self.norms[1](x+self.drop(self.cross_attn(x+query,memory,memory,key_padding_mask=~valid,need_weights=False)[0]))
        return self.norms[2](x+self.drop(self.ff(x)))

class ACTHead(nn.Module):
    def __init__(self,c):
        super().__init__();self.config=c;d=c.act_hidden_size
        self.memory_projection=nn.Linear(c.condition_hidden_size,d)
        self.query=nn.Embedding(c.chunk_size,d)
        self.posterior=nn.ModuleList([PosteriorLayer(c) for _ in range(c.act_posterior_layers)])
        self.posterior_cls=nn.Embedding(1,d)
        self.posterior_state=nn.Linear(c.robot_state_feature.shape[0],d) if c.state_input_enabled else None
        self.posterior_action=nn.Linear(c.action_feature.shape[0],d)
        self.posterior_stats=nn.Linear(d,c.act_latent_dim*2)
        self.latent_projection=nn.Linear(c.act_latent_dim,d)
        self.latent_position=nn.Embedding(1,d)
        self.decoder=nn.ModuleList([DecoderLayer(c) for _ in range(c.act_decoder_layers)])
        self.decoder_norm=nn.LayerNorm(d);self.action_output=nn.Linear(d,c.action_feature.shape[0])
        posterior_extra = 2 if c.state_input_enabled else 1
        positions=torch.arange(c.chunk_size+posterior_extra).float()[:,None]
        angles=positions*torch.exp(torch.arange(0,d,2).float()*(-math.log(10000)/d))
        pos=torch.zeros(1,c.chunk_size+posterior_extra,d);pos[0,:,0::2]=angles.sin();pos[0,:,1::2]=angles.cos()
        self.register_buffer('posterior_position',pos)
        # Reference transformer initializes matrices with Xavier uniform.
        for p in self.parameters():
            if p.ndim>1:nn.init.xavier_uniform_(p)

    def encode_posterior(self,state,actions,is_pad):
        c=self.config;b=len(state)
        if actions.shape!=(b,c.chunk_size,c.action_feature.shape[0]) or is_pad.shape!=actions.shape[:2] or is_pad.dtype!=torch.bool:
            raise ValueError('Invalid posterior actions/padding')
        if is_pad.all(1).any():raise ValueError('Each training sample needs a valid action')
        # Neutralize padding before projection as well as masking attention.
        actions=actions.masked_fill(is_pad[...,None],0)
        pieces=[self.posterior_cls.weight[None].expand(b,-1,-1)]
        if self.config.state_input_enabled:
            pieces.append(self.posterior_state(state)[:,None])
        pieces.append(self.posterior_action(actions))
        x=torch.cat(pieces,1)
        extra=2 if self.config.state_input_enabled else 1
        pad=torch.cat([torch.zeros(b,extra,dtype=torch.bool,device=state.device),is_pad],1)
        for layer in self.posterior:x=layer(x,self.posterior_position.to(x.dtype),pad)
        mu,logvar=self.posterior_stats(x[:,0]).float().chunk(2,-1)
        z=mu+torch.randn_like(mu)*(logvar*.5).exp()
        return z,mu,logvar

    def forward(self,memory,valid,state,actions=None,is_pad=None):
        b=len(state);c=self.config
        if memory.ndim != 3 or memory.shape[0] != b or memory.shape[2] != c.condition_hidden_size or valid.shape != memory.shape[:2] or valid.dtype!=torch.bool or not valid.any(1).all():
            raise ValueError('ACT expects valid [B,N,condition_width] memory')
        if actions is None:
            z=state.new_zeros(b,c.act_latent_dim);mu=logvar=None
        else:z,mu,logvar=self.encode_posterior(state,actions,is_pad)
        memory=self.memory_projection(memory)
        latent=self.latent_projection(z.to(memory.dtype))[:,None]+self.latent_position.weight[None]
        memory=torch.cat([latent,memory],1)
        valid=torch.cat([torch.ones(b,1,dtype=torch.bool,device=valid.device),valid],1)
        query=self.query.weight[None].expand(b,-1,-1)
        x=torch.zeros_like(query)
        for layer in self.decoder:x=layer(x,query,memory,valid)
        return self.action_output(self.decoder_norm(x)),mu,logvar

def official_spatial_position(height, width, dim, device):
    """Official normalized DETR/ACT PositionEmbeddingSine, row-major grid."""
    ones=torch.ones(1,height,width,device=device)
    y=ones.cumsum(1);x=ones.cumsum(2)
    y=y/(y[:,-1:,:]+1e-6)*(2*math.pi)
    x=x/(x[:,:,-1:]+1e-6)*(2*math.pi)
    frequency=10000**(2*(torch.arange(dim//2,device=device)//2)/(dim//2))
    x=x[...,None]/frequency;y=y[...,None]/frequency
    x=torch.stack((x[...,0::2].sin(),x[...,1::2].cos()),dim=4).flatten(3)
    y=torch.stack((y[...,0::2].sin(),y[...,1::2].cos()),dim=4).flatten(3)
    return torch.cat((y,x),dim=3).permute(0,3,1,2)

class OfficialJointACTHead(ACTHead):
    """Original ACT joint encoder and positional cross attention; state9/action7."""
    def __init__(self,c):
        super().__init__(c)
        from .official_transformer import Transformer
        # Keep the CVAE posterior and action queries; replace legacy memory decoder.
        del self.memory_projection,self.decoder,self.decoder_norm,self.latent_position
        self.proprio_projection=nn.Linear(c.robot_state_feature.shape[0],c.act_hidden_size) if c.state_input_enabled else None
        self.additional_position=nn.Embedding(2 if c.state_input_enabled else 1,c.act_hidden_size)
        self.transformer=Transformer(d_model=c.act_hidden_size,nhead=c.act_heads,
            num_encoder_layers=c.act_encoder_layers,num_decoder_layers=c.act_decoder_layers,
            dim_feedforward=c.act_ffn,dropout=c.act_dropout,activation='relu',
            normalize_before=False,return_intermediate_dec=True)

    def forward(self,memory,valid,state,actions=None,is_pad=None):
        b=len(state);c=self.config
        gh,gw=c.spatial_grid_hw;n=gh*gw
        if memory.shape!=(b,n,c.act_hidden_size) or valid.shape!=(b,n) or valid.dtype!=torch.bool or not valid.all():
            raise ValueError('Official ACT requires all native spatial features, including background tokens')
        if actions is None:
            z=state.new_zeros(b,c.act_latent_dim);mu=logvar=None
        else:z,mu,logvar=self.encode_posterior(state,actions,is_pad)
        src=memory.transpose(1,2).reshape(b,c.act_hidden_size,gh,gw)
        pos=official_spatial_position(gh,gw,c.act_hidden_size,src.device).to(src.dtype)
        # Official Transformer jointly encodes z, state and every spatial token.
        hs=self.transformer(src,None,self.query.weight,pos,
            self.latent_projection(z.to(src.dtype)),
            self.proprio_projection(state) if self.config.state_input_enabled else None,
            self.additional_position.weight)
        return self.action_output(hs[-1]),mu,logvar

class ResNet18SpatialEncoder(nn.Module):
    """Full ImageNet ResNet18 layer4, then grid8 and 512->960 projection."""
    def __init__(self,c,pretrained=False):
        super().__init__()
        from torchvision.models import resnet18,ResNet18_Weights
        self.backbone=resnet18(weights=None)
        self.initialization_info=dict(backbone='torchvision ResNet18 weights=None',projection='Linear512to960, PyTorch default')
        if pretrained:
            cache=Path(torch.hub.get_dir())/'checkpoints'/Path(ResNet18_Weights.DEFAULT.url).name
            if not cache.is_file():raise FileNotFoundError(cache)
            self.backbone.load_state_dict(torch.load(cache,map_location='cpu',weights_only=True),strict=True)
            self.initialization_info['backbone']='torchvision IMAGENET1K_V1 cached '+cache.name
        self.backbone.fc=nn.Identity();self.backbone.avgpool=nn.Identity()
        self.projection=nn.Linear(512,c.connector_hidden_size)
        self.freeze=c.resnet_freeze
        if self.freeze:self.backbone.requires_grad_(False)

    def train(self,mode=True):
        super().train(mode)
        if self.freeze:self.backbone.eval()
        return self

    def forward(self,image):
        from contextlib import nullcontext
        if image.ndim!=4 or image.shape[1]!=3:raise ValueError('Expected RGB [B,3,H,W]')
        x=(image.float()+1)*.5
        mean=x.new_tensor((.485,.456,.406))[None,:,None,None]
        std=x.new_tensor((.229,.224,.225))[None,:,None,None]
        x=((x-mean)/std).to(self.backbone.conv1.weight.dtype)
        with torch.no_grad() if self.freeze else nullcontext():
            x=self.backbone.maxpool(self.backbone.relu(self.backbone.bn1(self.backbone.conv1(x))))
            x=self.backbone.layer4(self.backbone.layer3(self.backbone.layer2(self.backbone.layer1(x))))
        if min(x.shape[-2:])<8:raise ValueError('Cannot upsample feature grid')
        tokens=torch.nn.functional.adaptive_avg_pool2d(x,(8,8)).flatten(2).transpose(1,2)
        return self.projection(tokens.to(self.projection.weight.dtype))

class NativeResNetSpatialEncoder(nn.Module):
    """Full layer4 map, with no feature pooling; 1x1 projection for teacher Mask width."""
    def __init__(self,c,pretrained=False):
        super().__init__()
        from torchvision.models import resnet18,resnet50,ResNet18_Weights,ResNet50_Weights
        constructor,weights,channels=(resnet18,ResNet18_Weights.DEFAULT,512) if c.resnet_variant=='resnet18' else (resnet50,ResNet50_Weights.DEFAULT,2048)
        self.backbone=constructor(weights=None)
        self.initialization_info=dict(backbone=c.resnet_variant+' weights=None',projection=f'Conv1x1 {channels}to{c.connector_hidden_size}; no pooling')
        if pretrained:
            cache=Path(torch.hub.get_dir())/'checkpoints'/Path(weights.url).name
            if not cache.is_file():raise FileNotFoundError(cache)
            self.backbone.load_state_dict(torch.load(cache,map_location='cpu',weights_only=True),strict=True)
            self.initialization_info['backbone']=str(cache)
        self.backbone.fc=nn.Identity();self.backbone.avgpool=nn.Identity()
        self.projection=nn.Conv2d(channels,c.connector_hidden_size,1)
        self.freeze=c.resnet_freeze;self.normalization=c.vision_input_normalization
        if self.freeze:self.backbone.requires_grad_(False)

    def train(self,mode=True):
        super().train(mode)
        if self.freeze:self.backbone.eval()
        return self

    def forward(self,image):
        from contextlib import nullcontext
        x=image.float()
        if self.normalization=='imagenet':
            x=(x+1)*.5
            x=(x-x.new_tensor((.485,.456,.406))[None,:,None,None])/x.new_tensor((.229,.224,.225))[None,:,None,None]
        x=x.to(self.backbone.conv1.weight.dtype)
        with torch.no_grad() if self.freeze else nullcontext():
            x=self.backbone.maxpool(self.backbone.relu(self.backbone.bn1(self.backbone.conv1(x))))
            x=self.backbone.layer4(self.backbone.layer3(self.backbone.layer2(self.backbone.layer1(x))))
        return self.projection(x).flatten(2).transpose(1,2)

class ACTSamModel(nn.Module):
    def encode_condition(self,image,target,state,gripper_mask=None):
        if self.config.act_fusion_type=='legacy_condition':
            return VisionMaskFlowModel.encode_condition(self,image,target,state)
        # Retain RGB/mask initialization; move fusion to the official joint transformer.
        rgb=self.embed_image(image)
        if self.config.gripper_mask_enabled:
            if gripper_mask is None:
                raise ValueError("This ACT checkpoint requires observation.gripper_mask")
            gh,gw=self.config.spatial_grid_hw
            def encode_mask(mask,encoder):
                resized=torch.nn.functional.interpolate(mask.float(),size=(4*gh,4*gw),mode="area")
                return encoder.mask_downscaling(resized.to(encoder.mask_downscaling[0].weight.dtype)).to(rgb.dtype)
            target_feature=encode_mask(target,self.mask_fusion)
            gripper_feature=encode_mask(gripper_mask,self.gripper_mask_fusion)
            target_feature=torch.where(target.flatten(1).any(1)[:,None,None,None],target_feature,torch.zeros_like(target_feature))
            gripper_feature=torch.where(gripper_mask.flatten(1).any(1)[:,None,None,None],gripper_feature,torch.zeros_like(gripper_feature))
            visual=self.three_way_fusion(rgb,target_feature,gripper_feature,self.config.spatial_grid_hw)
        else:
            if gripper_mask is not None:
                raise ValueError("Gripper mask supplied to a checkpoint configured without that branch")
            visual=self.mask_fusion(rgb,target,self.config.spatial_grid_hw)
        visual=self.visual_projection(visual)
        return visual,torch.ones(visual.shape[:2],device=visual.device,dtype=torch.bool)
    embed_image=VisionMaskFlowModel.embed_image
    def __init__(self,c):
        super().__init__();self.config=c
        # Loading a saved policy never depends on the ImageNet cache.
        self.resnet_encoder=(NativeResNetSpatialEncoder(c) if c.act_native_spatial else ResNet18SpatialEncoder(c) if c.resnet_variant=='resnet18' else ResNetSpatialEncoder(grid_size=8,output_size=c.connector_hidden_size,pretrained=False,freeze=c.resnet_freeze,normalization=c.vision_input_normalization))
        self.mask_fusion=SamStyleMaskFusion(c.connector_hidden_size,c.mask_in_chans)
        if c.gripper_mask_enabled:
            self.gripper_mask_fusion=SamStyleMaskFusion(c.connector_hidden_size,c.mask_in_chans)
            self.three_way_fusion=ACTThreeWayVisualFusion(c.connector_hidden_size)
        if c.act_fusion_type=='legacy_condition':
            self.state_proj=nn.Linear(c.max_state_dim,c.connector_hidden_size)
            self.condition_encoder=ConditionEncoder(c)
            self.act=ACTHead(c)
        else:
            self.visual_projection=nn.Linear(c.connector_hidden_size,c.act_hidden_size)
            self.act=OfficialJointACTHead(c)

class ACTSamPolicy(VisionMaskFlowPolicy):
    config_class=ACTSamConfig
    name='act_sam'
    def __init__(self,config):
        PreTrainedPolicy.__init__(self,config);config.validate_features()
        self.model=ACTSamModel(config);self.reset()

    def prepare_observation(self,batch):
        if not self.config.act_native_spatial:return super().prepare_observation(batch)
        # Reuse strict raw RGB/state/Mask validity checks before the aligned resize.
        self._target_mask(batch)
        from torch.nn import functional as F
        from lerobot.policies.common.vla_utils import pad_vector
        image=batch[self.config.mask_camera]
        image=image.float()/255. if image.dtype==torch.uint8 else image.float()
        size=tuple(self.config.resize_imgs_with_padding)
        image=F.interpolate(image,size=size,mode='bilinear',align_corners=False)
        mask=F.interpolate(batch[self.config.target_mask_key].to(device=image.device,dtype=torch.float32),size=size,mode='nearest')
        original=batch[self.config.target_mask_key].flatten(1).any(1)
        if (original & ~mask.flatten(1).any(1)).any():raise ValueError('Target vanished during aligned resize')
        if self.config.gripper_mask_enabled:
            if 'observation.gripper_mask' not in batch or 'observation.gripper_mask_valid' not in batch:
                raise ValueError('This ACT checkpoint requires gripper mask and validity inputs')
            raw_gripper=batch['observation.gripper_mask']
            valid=batch['observation.gripper_mask_valid']
            if raw_gripper.shape != (image.shape[0],1,*batch[self.config.mask_camera].shape[-2:]):
                raise ValueError('gripper_mask must align with RGB as [B,1,H,W]')
            if valid.shape != (len(image),) or valid.dtype != torch.bool or not valid.all():
                raise ValueError('Gripper mask unavailable; reacquire a synchronized observation')
            gripper=F.interpolate(raw_gripper.to(device=image.device,dtype=torch.float32),size=size,mode='nearest')
            if not torch.isfinite(gripper).all() or ((gripper<0)|(gripper>1)).any():
                raise ValueError('gripper_mask must contain finite values in [0,1]')
            nonempty=raw_gripper.flatten(1).any(1)
            if (nonempty & ~gripper.flatten(1).any(1)).any():
                raise ValueError('Gripper mask vanished during aligned resize')
            return image*2-1,mask,pad_vector(batch['observation.state'],self.config.max_state_dim),gripper
        return image*2-1,mask,pad_vector(batch['observation.state'],self.config.max_state_dim)

    def forward(self,batch,noise=None,time=None,reduction='mean'):
        prepared=self.prepare_observation(batch)
        image,target,state=prepared[:3]; gripper=prepared[3] if len(prepared)>3 else None
        actions=batch['action'];pad=batch.get('action_is_pad')
        if pad is None:pad=torch.zeros(actions.shape[:2],dtype=torch.bool,device=actions.device)
        if not torch.isfinite(actions).all():raise ValueError('Nonfinite actions')
        memory,valid=self.model.encode_condition(image,target,state,gripper)
        head=getattr(self,'_training_act_executor',self.model.act) if self.training else self.model.act
        state_dim=self.config.robot_state_feature.shape[0]
        predicted,mu,logvar=head(memory,valid,state[:,:state_dim],actions,pad)
        error=(predicted.float()-actions.float()).abs().masked_fill(pad[...,None],0)
        count=(~pad).sum(1).clamp_min(1)
        reconstruction=error.sum((1,2))/(count*7)
        latent_kl=-.5*(1+logvar-mu.square()-logvar.exp()).sum(1)
        loss=reconstruction+self.config.latent_kl_weight*latent_kl
        metrics={'action_l1':reconstruction.detach(),'latent_kl':latent_kl.detach(),'weighted_total_loss':loss.detach(),
                 'translation_l1':error[...,:3].sum((1,2)).detach()/(count*3),
                 'rotation_l1':error[...,3:6].sum((1,2)).detach()/(count*3),
                 'gripper_l1':error[...,6].sum(1).detach()/count,
                 'posterior_mu_abs':mu.detach().abs().mean(1),'posterior_std':(logvar.detach()*.5).exp().mean(1)}
        if reduction not in ('none','mean'):raise ValueError(reduction)
        return (loss if reduction=='none' else loss.mean()),metrics

    @torch.no_grad()
    def predict_action_chunk(self,batch,noise=None,use_cache=None):
        self.eval()
        try:
            prepared=self.prepare_observation(batch);image,target,state=prepared[:3];gripper=prepared[3] if len(prepared)>3 else None
        except ValueError:self.reset();raise
        memory,valid=self.model.encode_condition(image,target,state,gripper)
        return self.model.act(memory,valid,state[:,:self.config.robot_state_feature.shape[0]])[0]

    @classmethod
    def from_pretrained(cls,path,*,config=None,strict=True,**kwargs):
        if not strict:raise ValueError('ACT loads must be strict')
        stored=ACTSamConfig.from_pretrained(path)
        if config is not None:
            for field in dataclasses.fields(stored):
                if field.name not in ('device','pretrained_path') and getattr(stored,field.name)!=getattr(config,field.name):raise ValueError('ACT config mismatch: '+field.name)
            stored.device=config.device
        policy=cls(stored);policy.load_state_dict(load_file(str(Path(path)/'model.safetensors')),strict=True)
        return policy.to(stored.device).eval()

    @classmethod
    def from_teacher_checkpoint(cls,path,**kwargs):
        raise ValueError('Use build_act_policy for audited ACT initialization; Flow conversion is not ACT initialization')
