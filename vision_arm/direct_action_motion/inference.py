"""Inference-only preparation; training and strict policy entry points stay unchanged.

CPU observations are copied and validated before H2D. Internal network inputs are
created here, never accepted as externally asserted prevalidated tensors.
"""
import numpy as np
import torch
from torch.nn import functional as F
from lerobot.policies.common.vla_utils import resize_with_pad, pad_vector
from vision_arm.smolvla.spatial_mask import prepare_mask


class DirectActionInference:
    def __init__(self, policy, preprocessor):
        self.policy, self.preprocessor = policy, preprocessor
        cfg = policy.config
        self.device = cfg.device
        self.state_mean = self.state_denom = None
        for step in preprocessor.steps:
            stats = getattr(step, "_tensor_stats", {}).get("observation.state", {})
            if "mean" in stats and "std" in stats:
                self.state_mean = stats["mean"].detach().cpu().numpy().copy()
                self.state_denom = stats["std"].detach().cpu().numpy().copy() + step.eps
                if not np.isfinite(self.state_mean).all() or not np.isfinite(self.state_denom).all() or (self.state_denom <= 0).any():
                    raise ValueError("Invalid state normalization statistics")
        self.image_hw = tuple(cfg.image_features[cfg.mask_camera].shape[1:])
        self.output_hw = tuple(reversed(cfg.resize_imgs_with_padding))
        # Ordinary runtime tensors: checkpoint parameters/buffers and keys do not change.
        self.mean = torch.tensor((.485, .456, .406), device=self.device)[None, :, None, None]
        self.std = torch.tensor((.229, .224, .225), device=self.device)[None, :, None, None]

    def _prepare(self, observation, motion, mask_valid=True):
        if type(mask_valid) is not bool or not mask_valid:
            raise ValueError("Target mask unavailable; reacquire observation")
        rgb = np.array(observation.rgb, copy=True)
        mask = np.array(observation.mask, copy=True)
        state = np.array(observation.state, dtype=np.float32, copy=True)
        motion = np.array(motion, dtype=np.float32, copy=True)
        if rgb.shape != (*self.image_hw, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected checkpoint-sized uint8 HWC RGB")
        if mask.shape != self.image_hw or mask.dtype != np.uint8 or not ((mask == 0) | (mask == 1)).all():
            raise ValueError("Expected aligned binary uint8 mask")
        if state.shape != (9,) or not np.isfinite(state).all():
            raise ValueError("Expected finite state [9]")
        if motion.shape != (5, 6) or not np.isfinite(motion).all():
            raise ValueError("Expected finite causal motion increments [5,6]")
        if self.state_mean is not None:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                normalized = (state - self.state_mean) / self.state_denom
            if not np.isfinite(normalized).all():
                raise ValueError("Nonfinite normalized state")
        canonical_mask = self.image_hw == (256, 256) and self.output_hw == (512, 512)
        if not canonical_mask:
            # Validate disappearance and general geometry before any H2D transfer.
            cpu_mask = prepare_mask(torch.from_numpy(mask)[None, None].float(),
                torch.tensor([True]), torch.from_numpy(rgb).permute(2, 0, 1)[None],
                self.output_hw, require_valid=True, allow_empty_valid=True)
        nonempty = bool(mask.any())  # Valid empty mask remains supported.
        cfg = self.policy.config
        raw = {cfg.mask_camera: torch.from_numpy(rgb).permute(2, 0, 1),
               cfg.target_mask_key: torch.from_numpy(mask[None]).float(),
               cfg.target_mask_valid_key: torch.tensor(True),
               "observation.state": torch.from_numpy(state)}
        # Retain the exact shared normalization pipeline/statistics/epsilon.
        batch = self.preprocessor(raw)
        image = batch[cfg.mask_camera]
        if image.dtype == torch.uint8:
            image = image.float() / 255.
        image = resize_with_pad(image, *self.output_hw, pad_value=0)
        image = image * 2 - 1
        if cfg.vision_input_normalization == "imagenet":
            # Preserve trained float32 rounding, including the [-1,1] roundtrip.
            image = ((image.float() + 1.) * .5 - self.mean) / self.std
        image = image.to(self.policy.model.resnet_encoder.backbone.conv1.weight.dtype)
        if canonical_mask:
            # For binary masks, nearest x2 then area /16 equals area /8 exactly.
            # Counts and denominators are powers of two, hence exact in float32.
            target = F.interpolate(batch[cfg.target_mask_key], size=(32, 32), mode="area")
        else:
            # General geometry retains nearest resizing and LEFT/TOP padding,
            # including disappearance rejection, entirely on CPU before H2D.
            target = F.interpolate(cpu_mask.to(self.device), size=(32, 32), mode="area")
        state = pad_vector(batch["observation.state"], cfg.max_state_dim)
        motion = torch.from_numpy(motion)[None].to(self.device)
        present = torch.tensor([nonempty], device=self.device)[:, None, None]
        return image, target, state, motion, present

    @torch.inference_mode()
    def _forward(self, prepared):
        if self.policy.training:
            raise RuntimeError("Optimized inference requires an eval policy")
        image, target, state, motion, present = prepared
        model = self.policy.model
        encoder = model.resnet_encoder
        feature = encoder.extract_layer3(image)
        visual = encoder.projection(encoder.pool_to_tokens(feature).to(encoder.projection.weight.dtype))
        fusion = model.mask_fusion
        dense = fusion.mask_downscaling(target.to(fusion.mask_downscaling[0].weight.dtype))
        prompt = dense.flatten(2).transpose(1, 2).to(visual.dtype)
        visual = (visual + torch.where(present, prompt, torch.zeros_like(prompt))) * 960**.5
        memory, valid = model.condition_encoder(visual, model.state_proj(state), motion)
        query = model.action_queries.expand(len(image), -1, -1) + model.condition_encoder.time_positions
        return model.action_out(model.action_decoder(query, memory, memory_key_padding_mask=~valid))
