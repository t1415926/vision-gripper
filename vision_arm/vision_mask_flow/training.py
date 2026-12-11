"""Student construction hook for the shared wrist trainer."""
import json
from pathlib import Path
import torch
from .configuration import VisionMaskFlowConfig
from .modeling import VisionMaskFlowPolicy
from .processor import make_vision_mask_flow_pre_post_processors


def build_student_policy(args, manifest, device):
    if args.resume:
        cfg = VisionMaskFlowConfig.from_pretrained(args.resume)
        for key in ('vision_backend', 'resnet_variant', 'resnet_feature_stage',
                    'resnet_pretrained', 'resnet_freeze', 'vision_grid_size',
                    'vision_input_normalization'):
            requested = getattr(args, key, None)
            if requested is not None and requested != getattr(cfg, key):
                raise ValueError(f'Resume vision architecture differs: {key}')
        cfg.device = str(device)
        policy = VisionMaskFlowPolicy.from_pretrained(args.resume, config=cfg)
    else:
        vision_args = {}
        for key in ('resnet_variant', 'resnet_feature_stage', 'resnet_pretrained',
                    'resnet_freeze', 'vision_grid_size', 'vision_input_normalization'):
            value = getattr(args, key, None)
            if value is not None:
                vision_args[key] = value
        vision_args['vision_backend'] = args.vision_backend or 'smolvlm'
        if vision_args['vision_backend'] == 'resnet50' and 'vision_input_normalization' not in vision_args:
            vision_args['vision_input_normalization'] = (
                'imagenet' if vision_args.get('resnet_pretrained', False) else 'minus_one_one')
        policy = VisionMaskFlowPolicy.from_teacher_checkpoint(
            args.teacher_checkpoint, device=device, **vision_args)
    cfg = policy.config
    if cfg.robot_state_feature.shape != (9,) or cfg.action_feature.shape != (7,):
        raise ValueError('Wrist trainer requires state=9 and action=7')
    if tuple(cfg.image_features[cfg.mask_camera].shape[1:]) != tuple(manifest['image_hw']):
        raise ValueError('Manifest and teacher image geometry differ')
    stats = {k: {field: torch.tensor(v[field], dtype=torch.float32) for field in ('mean', 'std')}
             for k, v in manifest['normalization'].items()}
    # Teacher front-end/action weights are meaningful only in the original units.
    source = Path(args.resume or args.teacher_checkpoint)
    saved_stats = torch.load(source / 'normalization_stats.pt', weights_only=True, map_location='cpu')
    for key in ('observation.state', 'action'):
        for field in ('mean', 'std'):
            if not torch.equal(stats[key][field], saved_stats[key][field]):
                raise ValueError(f'Normalization differs from checkpoint: {key}/{field}')
    pre, post = make_vision_mask_flow_pre_post_processors(cfg, stats)
    if not args.resume and int(__import__('os').environ.get('RANK', '0')) == 0:
        (Path(args.output) / 'migration_report.json').write_text(json.dumps(cfg.provenance, indent=2) + '\n')
    return policy, pre, post, stats
