# Copyright 2025 HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# embed_prefix adapted from LeRobot 9f45b7b37cc4b33f8ecdb503aa4d209370bd528d.
"""Single-camera spatial mask extension; flow matching and KV caching are inherited."""
import dataclasses
import math
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, VLAFlowMatching, pad_tensor

from .configuration_mask_smolvla import MaskSmolVLAConfig
from .spatial_mask import SamStyleMaskFusion, SpatialMaskFusion, prepare_mask


class MaskVLAFlowMatching(VLAFlowMatching):
    def __init__(self, config, rtc_processor=None):
        if config.compile_model:
            raise ValueError('Compile is not supported by the mask baseline yet')
        super().__init__(config, rtc_processor)
        hidden_size = self.vlm_with_expert.config.text_config.hidden_size
        self.mask_fusion = (SamStyleMaskFusion(hidden_size, config.mask_in_chans)
                            if config.mask_fusion_type == 'sam_dense' else
                            SpatialMaskFusion(hidden_size, config.mask_init_std))

    def embed_prefix(
        self, images, img_masks, lang_tokens, lang_masks, state: torch.Tensor = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images with SigLIP and language tokens with embedding layer to prepare
        for SmolVLM transformer processing.
        """
        embs = []
        pad_masks = []
        att_masks = []
        for _img_idx, (
            img,
            img_mask,
        ) in enumerate(zip(images, img_masks, strict=False)):
            img, target_mask = img
            if self.add_image_special_tokens:
                image_start_token = (
                    self.vlm_with_expert.embed_language_tokens(
                        self.global_image_start_token.to(device=self.vlm_with_expert.vlm.device)
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )
                image_start_mask = torch.ones_like(
                    image_start_token[:, :, 0], dtype=torch.bool, device=image_start_token.device
                )
                att_masks += [0] * (image_start_mask.shape[-1])
                embs.append(image_start_token)
                pad_masks.append(image_start_mask)

            vlm_config = self.vlm_with_expert.config
            patch = vlm_config.vision_config.patch_size
            scale = vlm_config.scale_factor
            height, width = img.shape[-2:]
            # SmolVLM connector pixel_shuffle emits row-major spatial cells.
            # It reshapes to a square internally; reject ambiguous layouts.
            if height != width or height % (patch * scale):
                raise ValueError('Image must be square and divisible by patch_size * scale_factor')
            img_emb = self.vlm_with_expert.embed_image(img)
            grid = (height // (patch * scale), width // (patch * scale))
            img_emb = self.mask_fusion(img_emb, target_mask, grid)

            # Normalize image embeddings
            img_emb_dim = img_emb.shape[-1]
            img_emb = img_emb * torch.tensor(img_emb_dim**0.5, dtype=img_emb.dtype, device=img_emb.device)

            bsize, num_img_embs = img_emb.shape[:2]
            img_mask = img_mask[:, None].expand(bsize, num_img_embs)

            embs.append(img_emb)
            pad_masks.append(img_mask)

            att_masks += [0] * (num_img_embs)
            if self.add_image_special_tokens:
                image_end_token = (
                    self.vlm_with_expert.embed_language_tokens(
                        self.image_end_token.to(device=self.vlm_with_expert.vlm.device)
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )
                image_end_mask = torch.ones_like(
                    image_end_token[:, :, 0], dtype=torch.bool, device=image_end_token.device
                )
                embs.append(image_end_token)
                pad_masks.append(image_end_mask)
                att_masks += [0] * (image_end_mask.shape[1])
        lang_emb = self.vlm_with_expert.embed_language_tokens(lang_tokens)
        # Normalize language embeddings
        lang_emb_dim = lang_emb.shape[-1]
        lang_emb = lang_emb * math.sqrt(lang_emb_dim)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        state_emb = self.state_proj(state)
        state_emb = state_emb[:, None, :] if state_emb.ndim == 2 else state_emb
        embs.append(state_emb)
        bsize = state_emb.shape[0]
        device = state_emb.device

        states_seq_len = state_emb.shape[1]
        state_mask = torch.ones(bsize, states_seq_len, dtype=torch.bool, device=device)
        pad_masks.append(state_mask)

        # Set attention masks so that image and language inputs do not attend to state or actions
        att_masks += [1] * (states_seq_len)
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)
        att_masks = att_masks[None, :]

        seq_len = pad_masks.shape[1]
        if seq_len < self.prefix_length:
            embs = pad_tensor(embs, self.prefix_length, pad_value=0)
            pad_masks = pad_tensor(pad_masks, self.prefix_length, pad_value=0)
            att_masks = pad_tensor(att_masks, self.prefix_length, pad_value=0)

        att_masks = att_masks.expand(bsize, -1)

        return embs, pad_masks, att_masks


class MaskSmolVLAPolicy(SmolVLAPolicy):
    config_class = MaskSmolVLAConfig
    name = 'mask_smolvla'

    def __init__(self, config, **kwargs):
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.init_rtc_processor()
        self.model = MaskVLAFlowMatching(config, rtc_processor=self.rtc_processor)
        self.reset()

    def _target_mask(self, batch):
        cfg = self.config
        for key in (cfg.mask_camera, cfg.target_mask_key, cfg.target_mask_valid_key):
            if key not in batch:
                raise ValueError(f'Missing required observation: {key}')
        image = batch[cfg.mask_camera]
        if image.ndim != 4:
            raise ValueError('Provide a single batched frame [B,3,H,W]')
        valid = batch[cfg.target_mask_valid_key]
        camera_valid = batch.get(f'{cfg.mask_camera}_padding_mask')
        if camera_valid is not None and not camera_valid.bool().all():
            raise ValueError('The target camera must be present for every sample')
        size = cfg.resize_imgs_with_padding
        hw = (size[1], size[0]) if size else image.shape[-2:]
        return prepare_mask(batch[cfg.target_mask_key], valid, image, hw,
                            require_valid=cfg.require_valid_mask,
                            allow_empty_valid=cfg.allow_empty_valid_mask)

    def prepare_images(self, batch):
        target = self._target_mask(batch)
        images, image_validity = super().prepare_images(batch)
        # Internal paired image input is consumed only by our embed_prefix.
        return [(images[0], target)], image_validity

    @torch.no_grad()
    def select_action(self, batch, **kwargs):
        # Check even when the original policy still has queued actions.
        try:
            self._target_mask(batch)
        except ValueError:
            self.reset()
            raise
        return super().select_action(batch, **kwargs)

    @classmethod
    def from_pretrained(cls, pretrained_name_or_path, *, strict=True, **kwargs):
        if not strict:
            raise ValueError('Use from_base_pretrained to initialize new mask weights')
        return super().from_pretrained(pretrained_name_or_path, strict=True, **kwargs)

    @classmethod
    def from_base_pretrained(cls, path, *, mask_camera, revision=None,
                             local_files_only=False, **config_overrides):
        """Load all original policy weights; initialize ONLY the configured mask branch.

        Pass input_features/output_features matching the robot and normalization
        statistics to the processor. No action convention conversion is inferred.
        """
        base = SmolVLAConfig.from_pretrained(path, revision=revision,
                                            local_files_only=local_files_only)
        values = {f.name: getattr(base, f.name) for f in dataclasses.fields(SmolVLAConfig) if f.init}
        values.update(config_overrides)
        values.update(mask_camera=mask_camera, load_vlm_weights=False)
        config = MaskSmolVLAConfig(**values)
        policy = cls(config)
        filename = (str(Path(path) / 'model.safetensors') if Path(path).is_dir() else
                    hf_hub_download(str(path), 'model.safetensors', revision=revision,
                                    local_files_only=local_files_only))
        state = load_file(filename)
        if any(k.startswith('model.mask_fusion.') for k in state):
            raise ValueError('Base checkpoint must be original SmolVLA; mask warm-start is unsupported')
        incompatible = policy.load_state_dict(state, strict=False)
        expected = {f'model.mask_fusion.{key}' for key in policy.model.mask_fusion.state_dict()}
        if set(incompatible.missing_keys) != expected or incompatible.unexpected_keys:
            raise ValueError(f'Unexpected base checkpoint mismatch: {incompatible}')
        policy.to(config.device).eval()
        return policy
