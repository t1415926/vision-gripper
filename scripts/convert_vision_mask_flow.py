#!/usr/bin/env python
"""Explicit teacher-to-student initialization, no optimizer transfer."""
import argparse
from vision_arm.vision_mask_flow.conversion import convert_teacher_checkpoint

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher-checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--vlm-config-path')
    parser.add_argument('--vision-backend', choices=['smolvlm', 'resnet50'], default='smolvlm')
    parser.add_argument('--resnet-variant', default='resnet50')
    parser.add_argument('--resnet-feature-stage', default='layer3')
    parser.add_argument('--resnet-pretrained', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--resnet-freeze', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--vision-grid-size', type=int, default=8)
    parser.add_argument('--vision-input-normalization', choices=['imagenet', 'minus_one_one'])
    args = parser.parse_args()
    policy = convert_teacher_checkpoint(
        args.teacher_checkpoint, args.output, vlm_config_path=args.vlm_config_path,
        vision_backend=args.vision_backend, resnet_variant=args.resnet_variant,
        resnet_feature_stage=args.resnet_feature_stage, vision_grid_size=args.vision_grid_size,
        resnet_pretrained=args.resnet_pretrained, resnet_freeze=args.resnet_freeze,
        vision_input_normalization=args.vision_input_normalization)
    print({name: sum(p.numel() for p in module.parameters()) for name, module in policy.model.named_children()})
