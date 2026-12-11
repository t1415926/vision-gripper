"""Spatial condition encoder and per-expert-layer pre-RoPE K/V adapters."""
import torch
from torch import nn


def spatial_sincos(height, width, dim, device, dtype):
    """Explicit row-major [row sin, row cos, column sin, column cos]."""
    frequency = 10000 ** (-torch.arange(dim // 4, device=device).float() / (dim // 4))
    row, column = torch.meshgrid(torch.arange(height, device=device),
                                 torch.arange(width, device=device), indexing='ij')
    y = row.flatten()[:, None] * frequency
    x = column.flatten()[:, None] * frequency
    return torch.cat([y.sin(), y.cos(), x.sin(), x.cos()], -1).to(dtype)


class ConditionEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.condition_hidden_size
        self.visual_projection = nn.Linear(cfg.connector_hidden_size, d)
        self.state_projection = nn.Linear(cfg.connector_hidden_size, d)
        self.state_type_position = nn.Parameter(torch.empty(1, 1, d))
        nn.init.normal_(self.state_type_position, std=.02)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d, cfg.condition_num_heads, cfg.condition_intermediate_size,
                                       dropout=0., activation='gelu', batch_first=True, norm_first=True)
            for _ in range(cfg.condition_num_layers)])
        self.norm = nn.LayerNorm(d)

    def forward(self, visual, state, grid, valid=None):
        visual = self.visual_projection(visual)
        visual = visual + spatial_sincos(*grid, visual.shape[-1], visual.device, visual.dtype)
        state = self.state_projection(state)[:, None] + self.state_type_position
        hidden = torch.cat([visual, state], 1)
        if valid is None:
            valid = torch.ones(hidden.shape[:2], device=hidden.device, dtype=torch.bool)
        if valid.shape != hidden.shape[:2] or valid.dtype != torch.bool or not valid[:, -1].all():
            raise ValueError('Condition validity must include a valid state token')
        blocked = torch.zeros(hidden.shape[1], hidden.shape[1], device=hidden.device, dtype=torch.bool)
        blocked[:-1, -1] = True  # Visual tokens cannot read state; state sees all.
        for layer in self.layers:
            hidden = layer(hidden, src_mask=blocked, src_key_padding_mask=~valid)
        return self.norm(hidden), valid


class PrefixKVAdapter(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.condition_hidden_size
        ec = cfg.expert_config
        self.heads, self.head_dim = ec['num_key_value_heads'], ec['head_dim']
        self.norm = nn.LayerNorm(d)
        self.k_proj = nn.Linear(d, self.heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.heads * self.head_dim, bias=False)

    def forward(self, condition):
        hidden = self.norm(condition)
        shape = (*hidden.shape[:2], self.heads, self.head_dim)
        return self.k_proj(hidden).view(shape), self.v_proj(hidden).view(shape)


class FrozenPretrainedConditionEncoder(nn.Module):
    """Original backbone on visual/state tokens, without vocabulary or text input.

    Freeze parameters, not autograd: mask fusion and state projection still
    need derivatives through these layers. Emit original per-layer post-RoPE K/V.
    """
    def __init__(self, cfg):
        super().__init__()
        from transformers import LlamaConfig
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRMSNorm
        pc = LlamaConfig(**cfg.pretrained_condition_config)
        self.layers = nn.ModuleList([LlamaDecoderLayer(pc, i) for i in range(pc.num_hidden_layers)])
        self.norm = LlamaRMSNorm(pc.hidden_size, eps=pc.rms_norm_eps)
        self.head_dim = pc.head_dim
        self.groups = pc.num_attention_heads // pc.num_key_value_heads
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def encode(self, visual, state, valid=None):
        from lerobot.policies.smolvla.smolvlm_with_expert import apply_rope
        hidden = torch.cat([visual, state[:, None]], 1)
        b, length = hidden.shape[:2]
        if valid is None:
            valid = torch.ones((b, length), device=hidden.device, dtype=torch.bool)
        if valid.shape != (b, length) or valid.dtype != torch.bool or not valid[:, -1].all():
            raise ValueError('Condition validity must include a valid state token')
        visible = valid[:, None, :].expand(-1, length, -1).clone()
        visible[:, :-1, -1] = False
        positions = valid.long().cumsum(1) - 1
        cache = []
        for layer in self.layers:
            z = layer.input_layernorm(hidden).to(layer.self_attn.q_proj.weight.dtype)
            shape = (b, length, -1, self.head_dim)
            q = apply_rope(layer.self_attn.q_proj(z).view(shape), positions)
            k = apply_rope(layer.self_attn.k_proj(z).view(shape), positions)
            v = layer.self_attn.v_proj(z).view(shape)
            cache.append((k, v))
            keys = k.repeat_interleave(self.groups, dim=2).transpose(1, 2).float()
            values = v.repeat_interleave(self.groups, dim=2).transpose(1, 2)
            logits = (q.transpose(1, 2).float() @ keys.transpose(-1, -2)) * self.head_dim ** -.5
            logits = logits.masked_fill(~visible[:, None], torch.finfo(logits.dtype).min)
            attended = (logits.softmax(-1).to(values.dtype) @ values).transpose(1, 2).reshape(b, length, -1)
            hidden = hidden + layer.self_attn.o_proj(attended.to(layer.self_attn.o_proj.weight.dtype))
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        return tuple(cache), valid, self.norm(hidden)

    def forward(self, visual, state, grid=None, valid=None):
        cache, valid, _ = self.encode(visual, state, valid)
        return cache, valid
