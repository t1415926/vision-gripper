# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# http://www.apache.org/licenses/LICENSE-2.0
# Attention/residual and flow conventions adapted from LeRobot
# 9f45b7b37cc4b33f8ecdb503aa4d209370bd528d (smolvlm_with_expert.py).
"""Vision-only policy: construct vision modules and expert layers directly.

No complete VLM, text backbone, vocabulary embedding, tokenizer or teacher is
constructed. The only Llama layers are the retained action expert.
"""
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRMSNorm
from transformers.models.smolvlm.configuration_smolvlm import SmolVLMVisionConfig
from transformers.models.smolvlm.modeling_smolvlm import SmolVLMVisionTransformer, SmolVLMConnector
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.common.vla_utils import resize_with_pad, pad_vector, create_sinusoidal_pos_embedding
from lerobot.policies.common.flow_matching import (FlowConvention, sample_noise, sample_time_beta,
                                                  make_flow_matching_inputs, euler_integrate)
from lerobot.policies.smolvla.smolvlm_with_expert import apply_rope
from vision_arm.smolvla.spatial_mask import SamStyleMaskFusion, prepare_mask
from .configuration import VisionMaskFlowConfig
from .conditioning import ConditionEncoder, PrefixKVAdapter, FrozenPretrainedConditionEncoder


class ResNetSpatialEncoder(nn.Module):
    """ResNet-50 layer3 spatial encoder with configurable row-major spatial tokens."""
    def __init__(self, *, grid_size=8, output_size=960, pretrained=False, freeze=True,
                 normalization='minus_one_one'):
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50

        if type(grid_size) is not int or grid_size not in (8, 16):
            raise ValueError('ResNet grid must be 8 or 16')
        self.grid_size = grid_size
        self.output_size = output_size
        self.freeze = freeze
        self.normalization = normalization
        self.backbone = resnet50(weights=None)
        self.initialization_info = {
            'backbone': 'torchvision resnet50 weights=None (random initialization)',
            'projection': 'nn.Linear(1024, 960), PyTorch default initialization',
        }
        if pretrained:
            weights = ResNet50_Weights.DEFAULT
            checkpoint = Path(torch.hub.get_dir()) / 'checkpoints' / Path(weights.url).name
            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f'ImageNet ResNet-50 weights are not cached at {checkpoint}; '
                    'offline execution will not download weights')
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            self.backbone.load_state_dict(state, strict=True)
            self.initialization_info['backbone'] = (
                f'torchvision {weights.name} from cached file {checkpoint.name}')
        self.backbone.layer4 = nn.Identity()
        self.backbone.avgpool = nn.Identity()
        self.backbone.fc = nn.Identity()
        self.projection = nn.Linear(1024, output_size)
        if freeze:
            self.backbone.requires_grad_(False)
            self.backbone.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def extract_layer3(self, image):
        x = self.backbone.maxpool(self.backbone.relu(self.backbone.bn1(self.backbone.conv1(image))))
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        return self.backbone.layer3(x)

    def pool_to_tokens(self, feature_map):
        if feature_map.ndim != 4 or feature_map.shape[1] != 1024:
            raise ValueError('ResNet layer3 must produce [B,1024,H,W] features')
        if min(feature_map.shape[-2:]) < self.grid_size:
            raise ValueError('Spatial grid cannot upsample the ResNet feature map')
        pooled = F.adaptive_avg_pool2d(feature_map, (self.grid_size, self.grid_size))
        return pooled.flatten(2).transpose(1, 2)

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError('ResNet input must be RGB [B,3,H,W]')
        x = image.float()
        if self.normalization == 'imagenet':
            x = (x + 1.) * .5
            mean = x.new_tensor((.485, .456, .406))[None, :, None, None]
            std = x.new_tensor((.229, .224, .225))[None, :, None, None]
            x = (x - mean) / std
        x = x.to(dtype=self.backbone.conv1.weight.dtype)
        context = torch.no_grad() if self.freeze else nullcontext()
        with context:
            feature_map = self.extract_layer3(x)
        tokens = self.pool_to_tokens(feature_map)
        tokens = tokens.to(dtype=self.projection.weight.dtype)
        return self.projection(tokens)


@dataclass(frozen=True)
class ConditionCache:
    # K is post-RoPE, V is unrotated. Shapes [B, prefix, KV heads, head_dim].
    layers: tuple
    valid: torch.Tensor


class ConditionalActionExpert(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        ec = LlamaConfig(**cfg.expert_config)
        self.layers = nn.ModuleList([LlamaDecoderLayer(ec, i) for i in range(ec.num_hidden_layers)])
        self.norm = LlamaRMSNorm(ec.hidden_size, eps=ec.rms_norm_eps)
        self.self_attn_every_n_layers = cfg.self_attn_every_n_layers
        self.num_attention_heads = ec.num_attention_heads
        self.num_key_value_heads = ec.num_key_value_heads
        self.head_dim = ec.head_dim
        for i, layer in enumerate(self.layers):
            if not self.is_self_attention(i):
                width = ec.num_key_value_heads * ec.head_dim
                layer.self_attn.k_proj = nn.Linear(width, width, bias=ec.attention_bias)
                layer.self_attn.v_proj = nn.Linear(width, width, bias=ec.attention_bias)

    def is_self_attention(self, index):
        return index % self.self_attn_every_n_layers == 0

    def attend(self, q, k, v, visible):
        # Match pinned upstream eager attention, including float32 logits.
        groups = self.num_attention_heads // self.num_key_value_heads
        k = k.repeat_interleave(groups, dim=2).transpose(1, 2).float()
        v = v.repeat_interleave(groups, dim=2).transpose(1, 2)
        logits = q.transpose(1, 2).float() @ k.transpose(-1, -2)
        logits = logits * self.head_dim ** -.5
        logits = logits.masked_fill(~visible[:, None], torch.finfo(logits.dtype).min)
        output = logits.softmax(-1).to(v.dtype) @ v
        return output.transpose(1, 2).reshape(q.shape[0], q.shape[1], -1)

    def forward(self, hidden, cache):
        b, length = hidden.shape[:2]
        relative = torch.arange(length, device=hidden.device)[None].expand(b, -1)
        absolute = cache.valid.sum(1)[:, None] + relative
        prefix_visible = cache.valid[:, None].expand(-1, length, -1)
        causal = torch.ones(length, length, device=hidden.device, dtype=torch.bool).tril()
        for i, layer in enumerate(self.layers):
            z = layer.input_layernorm(hidden).to(layer.self_attn.q_proj.weight.dtype)
            shape = (b, length, -1, self.head_dim)
            q = layer.self_attn.q_proj(z).view(shape)
            k, v = cache.layers[i]
            if self.is_self_attention(i):
                q = apply_rope(q, absolute)
                action_k = apply_rope(layer.self_attn.k_proj(z).view(shape), absolute)
                action_v = layer.self_attn.v_proj(z).view(shape)
                k, v = torch.cat([k, action_k], 1), torch.cat([v, action_v], 1)
                visible = torch.cat([prefix_visible, causal[None].expand(b, -1, -1)], -1)
            else:
                # Adapters are BEFORE retained CA K/V transforms. Rotate prefix K
                # once before this projection; never rotate its output again.
                q = apply_rope(q, relative)
                k = layer.self_attn.k_proj(k.flatten(2).to(layer.self_attn.k_proj.weight.dtype))
                v = layer.self_attn.v_proj(v.flatten(2).to(layer.self_attn.v_proj.weight.dtype))
                k = k.view(b, -1, self.num_key_value_heads, self.head_dim)
                v = v.view(b, -1, self.num_key_value_heads, self.head_dim)
                visible = prefix_visible
            attended = self.attend(q, k, v, visible).to(layer.self_attn.o_proj.weight.dtype)
            hidden = hidden + layer.self_attn.o_proj(attended)
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        return self.norm(hidden)


class VisionMaskFlowModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        if cfg.vision_backend == 'smolvlm':
            vc = SmolVLMVisionConfig(**cfg.vision_config)
            self.vision_model = SmolVLMVisionTransformer(vc)
            # Keep the original connector construction and forward path unchanged.
            self.connector = SmolVLMConnector(SimpleNamespace(
                scale_factor=cfg.scale_factor, vision_config=vc,
                text_config=SimpleNamespace(hidden_size=cfg.connector_hidden_size)))
            self.resnet_encoder = None
        else:
            self.vision_model = None
            self.connector = None
            self.resnet_encoder = ResNetSpatialEncoder(
                grid_size=cfg.vision_grid_size, output_size=cfg.connector_hidden_size,
                pretrained=cfg.resnet_pretrained, freeze=cfg.resnet_freeze,
                normalization=cfg.vision_input_normalization)
        self.mask_fusion = SamStyleMaskFusion(cfg.connector_hidden_size, cfg.mask_in_chans)
        self.state_proj = nn.Linear(cfg.max_state_dim, cfg.connector_hidden_size)
        if cfg.condition_type == 'pretrained_frozen':
            self.condition_encoder = FrozenPretrainedConditionEncoder(cfg)
            self.prefix_adapters = nn.ModuleList()  # Original per-layer K/V already match the expert.
        else:
            self.condition_encoder = ConditionEncoder(cfg)
            self.prefix_adapters = nn.ModuleList([PrefixKVAdapter(cfg)
                                                 for _ in range(cfg.expert_config['num_hidden_layers'])])
        self.action_expert = ConditionalActionExpert(cfg)
        width = cfg.expert_config['hidden_size']
        self.action_in_proj = nn.Linear(cfg.max_action_dim, width)
        self.action_out_proj = nn.Linear(width, cfg.max_action_dim)
        self.action_time_mlp_in = nn.Linear(width * 2, width)
        self.action_time_mlp_out = nn.Linear(width, width)
        if self.config.vision_backend == 'smolvlm':
            self.vision_model.requires_grad_(False)
            self.connector.requires_grad_(False)
        self.cache_build_count = 0
        self.train()

    def train(self, mode=True):
        super().train(mode)
        if self.config.vision_backend == 'smolvlm':
            self.vision_model.eval()
            self.connector.eval()
        return self

    def embed_image(self, image):
        if self.config.vision_backend == 'resnet50':
            return self.resnet_encoder(image)
        return self.connector(self.vision_model(
            pixel_values=image.to(next(self.vision_model.parameters()).dtype),
            patch_attention_mask=None).last_hidden_state)

    def encode_condition(self, image, target, state):
        if self.config.vision_backend == 'resnet50':
            grid = (self.config.vision_grid_size, self.config.vision_grid_size)
        else:
            size = image.shape[-1] // (self.config.vision_config['patch_size'] * self.config.scale_factor)
            grid = (size, size)
        visual = self.embed_image(image)
        visual = self.mask_fusion(visual, target, grid) * self.config.connector_hidden_size ** .5
        return self.condition_encoder(visual, self.state_proj(state), grid)

    def build_cache(self, condition, valid):
        self.cache_build_count += 1
        if self.config.condition_type == 'pretrained_frozen':
            return ConditionCache(condition, valid)
        positions = valid.long().cumsum(1) - 1
        layers = []
        for adapter in self.prefix_adapters:
            k, v = adapter(condition)
            layers.append((apply_rope(k, positions), v))
        return ConditionCache(tuple(layers), valid)

    def embed_suffix(self, actions, time):
        hidden = self.action_in_proj(actions)
        temporal = create_sinusoidal_pos_embedding(time, self.config.expert_config['hidden_size'],
                         self.config.min_period, self.config.max_period, device=hidden.device).to(hidden.dtype)
        temporal = temporal[:, None].expand_as(hidden)
        return self.action_time_mlp_out(F.silu(self.action_time_mlp_in(torch.cat([hidden, temporal], -1))))

    def denoise_step(self, noisy_actions, time, cache):
        hidden = self.action_expert(self.embed_suffix(noisy_actions, time), cache)
        return self.action_out_proj(hidden.to(self.action_out_proj.weight.dtype))

    def forward(self, image, target, state, actions, noise=None, time=None):
        if noise is None:
            noise = sample_noise(actions.shape, actions.device)
        if time is None:
            time = sample_time_beta(actions.shape[0], actions.device, alpha=1.5, beta=1., scale=.999, offset=.001)
        noisy, velocity, _ = make_flow_matching_inputs(actions, noise, time, convention=FlowConvention.NOISE_AT_ONE)
        cache = self.build_cache(*self.encode_condition(image, target, state))
        return F.mse_loss(self.denoise_step(noisy, time, cache), velocity, reduction='none')

    def sample_actions(self, image, target, state, noise=None, use_cache=None):
        if noise is None:
            noise = sample_noise((len(state), self.config.chunk_size, self.config.max_action_dim), state.device)
        else:
            noise = noise.to(state.device, torch.float32)
        if noise.shape != (len(state), self.config.chunk_size, self.config.max_action_dim):
            raise ValueError('Noise must match padded action chunk shape')
        condition, valid = self.encode_condition(image, target, state)
        enabled = self.config.use_cache if use_cache is None else use_cache
        cache = self.build_cache(condition, valid) if enabled else None
        return euler_integrate(
            lambda x, t: self.denoise_step(x, t, cache if enabled else self.build_cache(condition, valid)),
            noise, self.config.num_steps, convention=FlowConvention.NOISE_AT_ONE)


class VisionMaskFlowPolicy(PreTrainedPolicy):
    config_class = VisionMaskFlowConfig
    name = 'vision_mask_flow'

    def __init__(self, config):
        super().__init__(config)
        config.validate_features()
        self.model = VisionMaskFlowModel(config)
        self.reset()

    def reset(self):
        self._action_queue = deque(maxlen=self.config.n_action_steps)

    def get_optim_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    def _target_mask(self, batch):
        cfg = self.config
        for key in (cfg.mask_camera, cfg.target_mask_key, cfg.target_mask_valid_key, 'observation.state'):
            if key not in batch:
                raise ValueError(f'Missing required observation: {key}')
        image = batch[cfg.mask_camera]
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError('Expected single batched RGB [B,3,H,W]')
        if image.dtype != torch.uint8 and (not image.is_floating_point() or
                not torch.isfinite(image).all() or (image < 0).any() or (image > 1).any()):
            raise ValueError('RGB must be uint8 or finite float in [0,1]')
        camera_valid = batch.get(cfg.mask_camera + '_padding_mask')
        if camera_valid is not None and (camera_valid.shape != (len(image),) or not camera_valid.bool().all()):
            raise ValueError('Target camera must be present for every sample')
        state = batch['observation.state']
        if state.shape != (len(image), self.config.robot_state_feature.shape[0]) or not torch.isfinite(state).all():
            raise ValueError('Invalid state shape or nonfinite state')
        return prepare_mask(batch[cfg.target_mask_key], batch[cfg.target_mask_valid_key], image,
                            tuple(reversed(cfg.resize_imgs_with_padding)),
                            require_valid=True, allow_empty_valid=True)

    def prepare_observation(self, batch):
        target = self._target_mask(batch)
        image = batch[self.config.mask_camera]
        if image.dtype == torch.uint8:
            image = image.float() / 255.
        image = resize_with_pad(image, *reversed(self.config.resize_imgs_with_padding), pad_value=0)
        state = pad_vector(batch['observation.state'], self.config.max_state_dim)
        return image * 2 - 1, target, state

    def forward(self, batch, noise=None, time=None, reduction='mean'):
        image, target, state = self.prepare_observation(batch)
        actions = batch['action']
        if actions.shape != (len(state), self.config.chunk_size, self.config.action_feature.shape[0]):
            raise ValueError('Invalid action chunk shape')
        if not torch.isfinite(actions).all():
            raise ValueError('Nonfinite actions')
        losses = self.model(image, target, state, pad_vector(actions, self.config.max_action_dim), noise, time)
        losses = losses[..., :self.config.action_feature.shape[0]]
        padding = batch.get('action_is_pad')
        if padding is None:
            valid = torch.ones(actions.shape[:2], dtype=torch.bool, device=actions.device)
        else:
            if padding.shape != actions.shape[:2] or padding.dtype != torch.bool:
                raise ValueError('action_is_pad must be bool [B,chunk]')
            valid = ~padding
        losses = losses * valid[..., None]
        count = valid.sum(1) * losses.shape[-1]
        if reduction == 'none':
            loss = losses.sum((1, 2)) / count.clamp_min(1)
        elif reduction == 'mean':
            loss = losses.sum() / count.sum().clamp_min(1)
        else:
            raise ValueError('Reduction must be mean or none')
        return loss, {'loss': loss.detach().mean().item()}

    @torch.no_grad()
    def predict_action_chunk(self, batch, noise=None, use_cache=None):
        self.eval()
        try:
            observation = self.prepare_observation(batch)
        except ValueError:
            self.reset()
            raise
        return self.model.sample_actions(*observation, noise=noise, use_cache=use_cache)[
            ..., :self.config.action_feature.shape[0]]

    @torch.no_grad()
    def select_action(self, batch, noise=None):
        try:
            self._target_mask(batch)  # Validate even when actions are queued.
        except ValueError:
            self.reset()
            raise
        if not self._action_queue:
            actions = self.predict_action_chunk(batch, noise=noise)
            self._action_queue.extend(actions.transpose(0, 1)[:self.config.n_action_steps])
        return self._action_queue.popleft()

    @classmethod
    def from_pretrained(cls, path, *, config=None, strict=True, **kwargs):
        if not strict:
            raise ValueError('Student loads are always strict; use explicit teacher conversion')
        stored = VisionMaskFlowConfig.from_pretrained(path)
        if config is not None:
            # Permit only placement changes, never silently load another architecture.
            import dataclasses
            for field in dataclasses.fields(stored):
                if field.name not in ('device', 'pretrained_path') and getattr(stored, field.name) != getattr(config, field.name):
                    raise ValueError(f'Student config mismatch: {field.name}')
            stored.device = config.device
        policy = cls(stored)
        policy.load_state_dict(load_file(str(Path(path) / 'model.safetensors')), strict=True)
        return policy.to(stored.device).eval()

    @classmethod
    def from_teacher_checkpoint(cls, path, **kwargs):
        from .conversion import from_teacher_checkpoint
        return from_teacher_checkpoint(path, **kwargs)
