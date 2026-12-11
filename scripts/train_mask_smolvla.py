#!/usr/bin/env python
"""Fine-tune from a base SmolVLA checkpoint on aligned, tensor-only .pt samples.

See docs/smolvla-spatial-mask-implementation.md for the explicit data contract.
No random geometric augmentation is applied by this entry point.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader, Dataset
from lerobot.configs import FeatureType, PolicyFeature
from vision_arm.smolvla.modeling_mask_smolvla import MaskSmolVLAPolicy
from vision_arm.smolvla.processor_mask_smolvla import make_mask_smolvla_pre_post_processors


class AlignedSamples(Dataset):
    def __init__(self, directory):
        self.paths = sorted(Path(directory).glob('*.pt'))
        if not self.paths:
            raise ValueError('No .pt training samples found')

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return torch.load(self.paths[index], map_location='cpu', weights_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-checkpoint', required=True)
    parser.add_argument('--samples', required=True)
    parser.add_argument('--stats', required=True, help='tensor-only .pt normalization statistics')
    parser.add_argument('--output', required=True)
    parser.add_argument('--camera', default='observation.images.agentview')
    parser.add_argument('--mask-fusion-type', choices=['occupancy_linear', 'sam_dense'], default='occupancy_linear')
    parser.add_argument('--mask-in-chans', type=int, default=16)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.mask_in_chans <= 0 or args.mask_in_chans % 4:
        parser.error('mask-in-chans must be positive and divisible by 4')
    if args.steps < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error('steps, batch-size, and lr must be positive')
    output = Path(args.output)
    if output.exists():
        raise ValueError('Output path already exists; choose a new training run directory')
    torch.manual_seed(args.seed)
    dataset = AlignedSamples(args.samples)
    sample = dataset[0]
    rgb, state, action = sample[args.camera], sample['observation.state'], sample['action']
    if rgb.ndim != 3 or rgb.shape[0] != 3 or state.ndim != 1 or action.ndim != 2:
        raise ValueError('Expected unbatched RGB [3,H,W], state [S], action [T,A]')
    stats = torch.load(args.stats, map_location='cpu', weights_only=True)
    for key, width in (('observation.state', state.shape[0]), ('action', action.shape[1])):
        for field in ('mean', 'std'):
            value = stats[key][field]
            if value.shape != (width,) or not torch.isfinite(value).all():
                raise ValueError(f'Invalid {key} {field} statistics')
        if (stats[key]['std'] <= 0).any():
            raise ValueError(f'{key} std must be positive')
    policy = MaskSmolVLAPolicy.from_base_pretrained(
        args.base_checkpoint, mask_camera=args.camera, device=args.device,
        input_features={args.camera: PolicyFeature(FeatureType.VISUAL, tuple(rgb.shape)),
                        'observation.state': PolicyFeature(FeatureType.STATE, tuple(state.shape))},
        output_features={'action': PolicyFeature(FeatureType.ACTION, (action.shape[1],))},
        chunk_size=action.shape[0], n_action_steps=min(5, action.shape[0]),
        freeze_vision_encoder=True, train_expert_only=True,
        mask_fusion_type=args.mask_fusion_type, mask_in_chans=args.mask_in_chans,
    )
    if state.shape[0] > policy.config.max_state_dim or action.shape[1] > policy.config.max_action_dim:
        raise ValueError('Robot dimensions exceed the base checkpoint projection dimensions')
    pre, post = make_mask_smolvla_pre_post_processors(policy.config, stats)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad), lr=args.lr)
    policy.train()
    step = 0
    while step < args.steps:
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss, _ = policy(pre(batch))
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
            optimizer.step()
            step += 1
            if step == 1 or step % 100 == 0 or step == args.steps:
                print(f'step={step} loss={loss.item():.6f}', flush=True)
            if step == args.steps:
                break
    output.mkdir(parents=True)
    policy.save_pretrained(output)
    pre.save_pretrained(output)
    post.save_pretrained(output)
    torch.save(stats, output / 'normalization_stats.pt')
    (output / 'training_run.json').write_text(json.dumps(vars(args), indent=2) + '\n')


if __name__ == '__main__':
    main()
