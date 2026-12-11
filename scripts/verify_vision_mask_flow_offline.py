#!/usr/bin/env python
"""Deny network, teacher and tokenizer construction while loading a real student."""
import argparse
import json
from pathlib import Path
import socket
from unittest.mock import patch
import torch
from transformers import AutoConfig, AutoTokenizer, AutoProcessor, SmolVLMForConditionalGeneration
from vision_arm.vision_mask_flow.configuration import VisionMaskFlowConfig
from vision_arm.vision_mask_flow.modeling import VisionMaskFlowPolicy
from vision_arm.vision_mask_flow.processor import make_vision_mask_flow_pre_post_processors
from vision_arm.training.wrist_data import WristDataset
from torch.utils.data import default_collate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    root = Path(a.checkpoint)
    def denied(*args, **kwargs):
        raise AssertionError('Network/tokenizer/teacher construction forbidden')
    with patch.object(socket.socket, 'connect', denied), \
         patch.object(AutoConfig, 'from_pretrained', denied), \
         patch.object(AutoTokenizer, 'from_pretrained', denied), \
         patch.object(AutoProcessor, 'from_pretrained', denied), \
         patch.object(SmolVLMForConditionalGeneration, '__init__', denied):
        cfg = VisionMaskFlowConfig.from_pretrained(root)
        cfg.device = 'cuda:0'
        policy = VisionMaskFlowPolicy.from_pretrained(root, config=cfg)
        stats = torch.load(root / 'normalization_stats.pt', map_location='cpu', weights_only=True)
        pre, post = make_vision_mask_flow_pre_post_processors(cfg, stats)
        ds = WristDataset(json.loads(Path(a.manifest).read_text()), 'val', cfg.chunk_size)
        batch = default_collate([ds[0]])
        ds.close()
        batch.pop('task')
        raw_actions = batch['action'].clone()
        batch = pre(batch)
        torch.testing.assert_close(post(batch['action']).cpu(), raw_actions, rtol=1e-5, atol=1e-6)
        noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, device='cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            chunk = policy.predict_action_chunk(batch, noise=noise)
            before = policy.model.cache_build_count
            actions = torch.stack([policy.select_action(batch, noise=noise) for _ in range(cfg.n_action_steps)], 1)
            torch.testing.assert_close(actions, chunk[:, :cfg.n_action_steps], rtol=0, atol=0)
            assert policy.model.cache_build_count == before + 1
        restored = post(chunk)
        assert torch.isfinite(restored).all()
        result = dict(checkpoint=str(root.resolve()), network_denied=True, tokenizer_denied=True,
                      teacher_construction_denied=True, input_keys=list(batch), chunk_shape=list(chunk.shape),
                      selected_shape=list(actions.shape), parameters=sum(p.numel() for p in policy.parameters()),
                      strict_load=True, normalization_roundtrip=True)
    Path(a.output).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
