"""Independent checkpoint type; reuses only the existing perception contracts."""
from dataclasses import dataclass
from pathlib import Path
import json
import torch
from torch import nn
from safetensors.torch import load_file
from lerobot.configs import PreTrainedConfig
from vision_arm.vision_mask_flow.configuration import VisionMaskFlowConfig
from vision_arm.vision_mask_flow.modeling import VisionMaskFlowPolicy, ResNetSpatialEncoder
from vision_arm.vision_mask_flow.conditioning import spatial_sincos
from vision_arm.smolvla.spatial_mask import SamStyleMaskFusion
from .motion import MOTION_SPEC


@PreTrainedConfig.register_subclass("direct_action_motion")
@dataclass
class DirectActionMotionConfig(VisionMaskFlowConfig):
    chunk_size: int = 5
    n_action_steps: int = 5
    max_action_dim: int = 7
    vision_backend: str = "resnet50"
    vision_input_normalization: str = "imagenet"
    motion_version: str = "causal-pose-window4-v1"
    action_decoder_layers: int = 2

    def __post_init__(self):
        super().__post_init__()
        if (self.chunk_size, self.n_action_steps, self.max_action_dim) != (5,5,7):
            raise ValueError("Direct motion model requires exactly five 7D actions")
        if self.vision_backend != "resnet50" or self.condition_type != "compact":
            raise ValueError("Direct motion model requires ResNet and compact condition encoder")
        if self.motion_version != "causal-pose-window4-v1" or self.action_decoder_layers != 2:
            raise ValueError("Unsupported direct motion architecture")

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        path = Path(path)
        if not path.is_dir() or json.loads((path/"config.json").read_text()).get("type") != "direct_action_motion":
            raise ValueError("Direct checkpoint required; Flow Matching resume is forbidden")
        return PreTrainedConfig.from_pretrained.__func__(cls, path, local_files_only=True)


class MotionConditionEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.condition_hidden_size
        self.visual_projection = nn.Linear(960, d)
        self.state_projection = nn.Linear(960, d)
        self.motion_projection = nn.Linear(6, d)
        self.token_type = nn.Embedding(3, d)
        self.register_buffer("spatial_positions", spatial_sincos(8,8,d,"cpu",torch.float32))
        # Five explicit control instants: .05, .10, .15, .20, .25 seconds.
        phase = torch.arange(1,6)[:,None] * 10000**(-torch.arange(d//2).float()/(d//2))
        self.register_buffer("time_positions", torch.cat([phase.sin(),phase.cos()],-1))
        layer = nn.TransformerEncoderLayer(d,cfg.condition_num_heads,cfg.condition_intermediate_size,
                    dropout=0.,activation="gelu",batch_first=True,norm_first=True)
        self.layers = nn.TransformerEncoder(layer,cfg.condition_num_layers,enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def attention_mask(self, device):
        return torch.zeros(70,70,device=device,dtype=torch.bool)  # All modalities read all modalities.

    def forward(self, visual, state, motion):
        b = len(visual)
        if visual.shape != (b,64,960) or state.shape != (b,960) or motion.shape != (b,5,6):
            raise ValueError("Expected visual [B,64,960], state [B,960], motion [B,5,6]")
        visual = self.visual_projection(visual) + self.spatial_positions + self.token_type.weight[0]
        state = self.state_projection(state)[:,None] + self.token_type.weight[1]
        motion = self.motion_projection(motion) + self.time_positions + self.token_type.weight[2]
        hidden = torch.cat([visual,state,motion],1)
        valid = torch.ones(b,70,device=hidden.device,dtype=torch.bool)
        return self.norm(self.layers(hidden,mask=self.attention_mask(hidden.device))), valid


class DirectActionMotionModel(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.resnet_encoder = ResNetSpatialEncoder(pretrained=cfg.resnet_pretrained,
                freeze=cfg.resnet_freeze,normalization=cfg.vision_input_normalization)
        self.mask_fusion = SamStyleMaskFusion(960,cfg.mask_in_chans)
        self.state_proj = nn.Linear(cfg.max_state_dim,960)
        self.condition_encoder = MotionConditionEncoder(cfg)
        d = cfg.condition_hidden_size
        self.action_queries = nn.Parameter(torch.randn(1,5,d)*.02)
        layer = nn.TransformerDecoderLayer(d,cfg.condition_num_heads,cfg.condition_intermediate_size,
                    dropout=0.,activation="gelu",batch_first=True,norm_first=True)
        self.action_decoder = nn.TransformerDecoder(layer,cfg.action_decoder_layers,norm=nn.LayerNorm(d))
        self.action_out = nn.Linear(d,7)

    def forward(self,image,target,state,motion):
        visual = self.mask_fusion(self.resnet_encoder(image),target,(8,8)) * 960**.5
        memory,valid = self.condition_encoder(visual,self.state_proj(state),motion)
        query = self.action_queries.expand(len(image),-1,-1) + self.condition_encoder.time_positions
        return self.action_out(self.action_decoder(query,memory,memory_key_padding_mask=~valid))


def masked_action_mse(prediction, actions, padding, reduction="mean"):
    if prediction.shape != actions.shape or actions.shape[1:] != (5,7):
        raise ValueError("Expected matching [B,5,7] actions")
    if padding.shape != actions.shape[:2] or padding.dtype != torch.bool:
        raise ValueError("Expected bool [B,5] action padding")
    if not torch.isfinite(prediction).all() or not torch.isfinite(actions).all():
        raise ValueError("Nonfinite actions")
    valid = ~padding
    losses = ((prediction-actions)**2).masked_fill(padding[...,None],0)
    count = valid.sum(1)*7
    if reduction == "none":
        return losses.sum((1,2))/count.clamp_min(1)
    if reduction == "mean":
        return losses.sum()/count.sum().clamp_min(1)
    raise ValueError("Unknown loss reduction")


class DirectActionMotionPolicy(VisionMaskFlowPolicy):
    config_class = DirectActionMotionConfig
    name = "direct_action_motion"

    def __init__(self,config):
        # Do not construct the old expert, noise/time layers or any teacher.
        nn.Module.__init__(self)
        self.config = config
        config.validate_features()
        if config.robot_state_feature.shape != (9,) or config.action_feature.shape != (7,):
            raise ValueError("Expected state=9 action=7")
        self.model = DirectActionMotionModel(config)
        self.reset()

    def _prediction(self,batch):
        motion = batch.get("observation.motion_increments")
        if motion is None or motion.shape != (len(batch["observation.state"]),5,6) or not torch.isfinite(motion).all():
            raise ValueError("Causal motion increments [B,5,6] required at training AND deployment")
        return self.model(*self.prepare_observation(batch),motion)

    def forward(self,batch,reduction="mean"):
        prediction = self._prediction(batch)
        padding = batch.get("action_is_pad",torch.zeros(prediction.shape[:2],device=prediction.device,dtype=torch.bool))
        loss = masked_action_mse(prediction,batch["action"],padding,reduction)
        return loss, {"loss":loss.detach().mean().item()}

    @torch.no_grad()
    def predict_action_chunk(self,batch):
        self.eval()
        return self._prediction(batch)

    @torch.no_grad()
    def select_action(self,batch):
        # Replan every observation; no hidden action queue or skipped history updates.
        return self.predict_action_chunk(batch)[:,0]

    def save_pretrained(self,path,**kwargs):
        path = Path(path)
        if (path/"config.json").exists() or (path/"model.safetensors").exists():
            raise FileExistsError("Refusing to overwrite checkpoint")
        super().save_pretrained(path,**kwargs)
        (path/"motion-spec.json").write_text(json.dumps(MOTION_SPEC,indent=2)+"\n")

    @classmethod
    def from_pretrained(cls,path,*,config=None,strict=True,**kwargs):
        if not strict:
            raise ValueError("Strict loading required")
        stored = DirectActionMotionConfig.from_pretrained(path)
        if json.loads((Path(path)/"motion-spec.json").read_text()) != MOTION_SPEC:
            raise ValueError("Motion estimator specification differs")
        if config is not None:
            import dataclasses
            for f in dataclasses.fields(stored):
                if f.name not in ("device","pretrained_path") and getattr(config,f.name)!=getattr(stored,f.name):
                    raise ValueError(f"Direct config mismatch: {f.name}")
            stored.device=config.device
        # A saved checkpoint supplies the backbone; never require ImageNet cache during reload.
        initialize = stored.resnet_pretrained
        stored.resnet_pretrained=False
        policy=cls(stored)
        stored.resnet_pretrained=initialize
        weights=load_file(str(Path(path)/"model.safetensors"))
        expected=set(policy.state_dict())
        if set(weights)!=expected:
            raise RuntimeError("Strict direct checkpoint key mismatch: missing="+str(sorted(expected-set(weights)))+
                               "; unexpected="+str(sorted(set(weights)-expected)))
        policy.load_state_dict(weights,strict=True)
        return policy.to(stored.device).eval()

    @classmethod
    def from_teacher_checkpoint(cls,*args,**kwargs):
        raise ValueError("Direct model is newly initialized; teacher migration forbidden")
