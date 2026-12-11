"""Spatially aligned mask prompting without changing the visual token count."""
import torch
from torch import nn
from torch.nn import functional as F


def prepare_mask(mask, valid, image, output_hw, *, require_valid=True, allow_empty_valid=False):
    """Match upstream SmolVLA's LEFT/TOP padding, using nearest mask resizing.

    Inputs are already batched and geometrically augmented together. Masks are
    binary/occupancy values in [0, 1], never RGB-normalized or independently cropped.
    """
    if image.ndim != 4 or image.shape[1] != 3:
        raise ValueError('Expected single-frame RGB [B,3,H,W]')
    if mask.ndim != 4 or mask.shape != (image.shape[0], 1, *image.shape[-2:]):
        raise ValueError('target_mask must be [B,1,H,W], aligned with the raw RGB')
    if valid.shape != (image.shape[0],) or valid.dtype != torch.bool:
        raise ValueError('target_mask_valid must be bool [B]')
    mask = mask.to(device=image.device, dtype=torch.float32)
    valid = valid.to(image.device)
    if not torch.isfinite(mask).all() or ((mask < 0) | (mask > 1)).any():
        raise ValueError('target_mask must contain finite values in [0,1]')
    initially_nonempty = mask.flatten(1).sum(1) > 0
    if not allow_empty_valid and (valid & ~initially_nonempty).any():
        raise ValueError('A valid target mask cannot be empty')
    if require_valid and not valid.all():
        raise ValueError('Target mask unavailable: reacquire observation before executing actions')
    mask = mask * valid[:, None, None, None]
    h, w = image.shape[-2:]
    oh, ow = output_hw
    if (h, w) != (oh, ow):
        ratio = max(w / ow, h / oh)
        rh, rw = int(h / ratio), int(w / ratio)
        if min(rh, rw) < 1:
            raise ValueError('Image aspect ratio is too extreme for target resolution')
        mask = F.interpolate(mask, size=(rh, rw), mode='nearest')
        mask = F.pad(mask, (ow - rw, 0, oh - rh, 0))
    if (valid & initially_nonempty & (mask.flatten(1).sum(1) == 0)).any():
        raise ValueError('Target vanished during resizing; increase input resolution')
    return mask


class SpatialMaskFusion(nn.Module):
    """Add an occupancy-weighted target embedding at each connector grid cell.

    Nonzero initialization avoids a closed, zero-initialized gate. A zero mask
    gives exactly the original features; background features are never removed.
    """
    def __init__(self, hidden_size, init_std=0.02):
        super().__init__()
        self.projection = nn.Linear(1, hidden_size, bias=False)
        nn.init.normal_(self.projection.weight, std=init_std)

    def forward(self, visual_tokens, mask, grid_hw):
        gh, gw = grid_hw
        if visual_tokens.ndim != 3 or visual_tokens.shape[1] != gh * gw:
            raise ValueError('Connector tokens do not match the verified spatial grid')
        if mask.shape[:2] != (visual_tokens.shape[0], 1):
            raise ValueError('Mask batch/channel dimensions do not match visual tokens')
        occupancy = F.adaptive_avg_pool2d(mask.float(), (gh, gw))
        occupancy = occupancy.flatten(2).transpose(1, 2)
        prompt = self.projection(occupancy.to(self.projection.weight.dtype))
        return visual_tokens + prompt.to(visual_tokens.dtype)


class LayerNorm2d(nn.Module):
    """Normalize channels independently at each pixel (SAM-style, epsilon 1e-6)."""
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        normalized = F.layer_norm(values.permute(0, 2, 3, 1), (x.shape[1],), eps=self.eps)
        normalized = normalized.permute(0, 3, 1, 2).to(x.dtype)
        return (normalized * self.weight[:, None, None] + self.bias[:, None, None]).to(x.dtype)


class SamStyleMaskFusion(nn.Module):
    """SAM-style dense prompt encoder adapted to the connector grid.

    Reference: facebookresearch/segment-anything at
    dca509fe793f601edb92606367a655c15ac00fdf (Apache-2.0).
    Independently implemented with PyTorch primitives; no SAM dependency/weights.
    Area resampling and per-sample zero-prompt gating are project adaptations.
    mask_init_std retains its original meaning for the linear branch only.
    """
    def __init__(self, hidden_size, mask_in_chans=16):
        super().__init__()
        if type(mask_in_chans) is not int or mask_in_chans <= 0 or mask_in_chans % 4:
            raise ValueError('mask_in_chans must be a positive integer divisible by 4')
        if type(hidden_size) is not int or hidden_size < 1:
            raise ValueError('hidden_size must be a positive integer')
        self.hidden_size = hidden_size
        self.mask_downscaling = nn.Sequential(
            nn.Conv2d(1, mask_in_chans // 4, kernel_size=2, stride=2),
            LayerNorm2d(mask_in_chans // 4), nn.GELU(),
            nn.Conv2d(mask_in_chans // 4, mask_in_chans, kernel_size=2, stride=2),
            LayerNorm2d(mask_in_chans), nn.GELU(),
            nn.Conv2d(mask_in_chans, hidden_size, kernel_size=1),
        )
        # Nonzero initialization includes the final projection; norm scales are one.
        for layer in self.mask_downscaling:
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_uniform_(layer.weight, a=5 ** .5)
                fan_in = layer.weight.shape[1] * layer.weight.shape[2] * layer.weight.shape[3]
                nn.init.uniform_(layer.bias, -fan_in ** -.5, fan_in ** -.5)

    def forward(self, visual_tokens, mask, grid_hw):
        if len(grid_hw) != 2 or any(type(n) is not int or n < 1 for n in grid_hw):
            raise ValueError('grid_hw must contain two positive integers')
        gh, gw = grid_hw
        if (visual_tokens.ndim != 3 or visual_tokens.shape[1:] != (gh * gw, self.hidden_size)
                or not visual_tokens.is_floating_point()):
            raise ValueError('Connector tokens do not match the verified spatial grid/hidden size')
        if (mask.ndim != 4 or mask.shape[:2] != (visual_tokens.shape[0], 1)
                or min(mask.shape[-2:]) < 1):
            raise ValueError('Mask must be [B,1,H,W] with matching batch and nonempty dimensions')
        weights = self.mask_downscaling[0].weight
        if weights.device != visual_tokens.device:
            raise ValueError('Mask fusion module and visual tokens must be on the same device')
        mask = mask.to(device=visual_tokens.device, dtype=torch.float32)
        if not torch.isfinite(mask).all() or ((mask < 0) | (mask > 1)).any():
            raise ValueError('target_mask must contain finite values in [0,1]')
        nonempty = mask.flatten(1).any(1)
        # Never pool to the final grid first: preserve within-cell spatial layout.
        if mask.shape[-2:] != (4 * gh, 4 * gw):
            mask = F.interpolate(mask, size=(4 * gh, 4 * gw), mode='area')
        dense = self.mask_downscaling(mask.to(dtype=weights.dtype))
        prompt = dense.flatten(2).transpose(1, 2).to(dtype=visual_tokens.dtype)
        prompt = torch.where(nonempty[:, None, None], prompt, torch.zeros_like(prompt))
        return visual_tokens + prompt


class ACTThreeWayVisualFusion(nn.Module):
    """1x1 RGB/target/gripper feature fusion, initialized to RGB + target."""
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.fusion = nn.Conv2d(3 * width, width, 1, bias=True)
        nn.init.zeros_(self.fusion.weight)
        nn.init.zeros_(self.fusion.bias)
        with torch.no_grad():
            eye = torch.eye(width)
            # Preserve the original RGB + target prompt branch.
            self.fusion.weight[:, :width, 0, 0].copy_(eye)
            self.fusion.weight[:, width:2*width, 0, 0].copy_(eye)
            self.fusion.weight[:, 2*width:, 0, 0].copy_(eye * 1e-6)

    def forward(self, rgb, target, gripper, grid_hw):
        gh, gw = grid_hw
        b, n, d = rgb.shape
        shape = (b, d, gh, gw)
        if n != gh * gw or target.shape != shape or gripper.shape != shape:
            raise ValueError("RGB, target and gripper features must share the spatial grid")
        if any(x.device != rgb.device or x.dtype != rgb.dtype for x in (target, gripper)):
            raise ValueError("Visual branches must share device and dtype")
        x = torch.cat((rgb.transpose(1, 2).reshape(shape), target, gripper), 1)
        return self.fusion(x).flatten(2).transpose(1, 2)
