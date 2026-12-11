"""torchrun/DDP trainer with deterministic grouped validation and TensorBoard.

Model creation is delayed until after CLI/data validation so --help works without
loading transformers. Every optimizer step sees equal per-rank sample counts.
"""
import argparse
import itertools
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import random
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from .wrist_data import CAMERA, WristDataset, digest


class BatchOffsetDistributedSampler(DistributedSampler):
    """Resume a deterministic epoch without loading already-consumed samples."""
    def __init__(self, dataset, *, batch_size, **kwargs):
        super().__init__(dataset, **kwargs)
        self.batch_size = batch_size
        self.start_batch = 0

    def __iter__(self):
        offset = self.start_batch * self.batch_size
        return itertools.islice(super().__iter__(), offset, None)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--base-checkpoint', help='Official smolvla_base directory or Hugging Face repo')
    p.add_argument('--output', required=True)
    p.add_argument('--resume', help='Complete checkpoint directory (step-XXXXXXXX)')
    p.add_argument('--policy-type', choices=['mask_smolvla', 'vision_mask_flow', 'act_sam', 'direct_action_motion'], default='mask_smolvla')
    p.add_argument('--act-native-spatial', action='store_true', help='Full ResNet layer4 spatial map without pooling')
    p.add_argument('--act-gripper-mask', action='store_true', help='Require synchronized gripper-mask sidecars for ACT')
    p.add_argument('--act-no-state', action='store_true', help='Ablation: omit robot state from ACT posterior and joint transformer')
    p.add_argument('--act-image-size', type=int, nargs=2, default=(512,512), metavar=('HEIGHT','WIDTH'))
    p.add_argument('--act-fusion-type', choices=['legacy_condition','official_joint'], default=None)
    p.add_argument('--latent-kl-weight', type=float, default=10.)
    p.add_argument('--teacher-checkpoint', help='Explicit sam_dense teacher initialization, never resume')
    p.add_argument('--act-init-checkpoint', help='ACT weights-only warm start; fresh optimizer and step zero')
    p.add_argument('--vision-backend', choices=['smolvlm', 'resnet50'], default=None)
    p.add_argument('--resnet-variant', default=None)
    p.add_argument('--resnet-feature-stage', default=None)
    p.add_argument('--resnet-pretrained', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--resnet-freeze', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--vision-grid-size', type=int, default=None)
    p.add_argument('--vision-input-normalization', choices=['imagenet', 'minus_one_one'], default=None)
    p.add_argument('--mask-fusion-type', choices=['occupancy_linear', 'sam_dense'], default=None,
                   help='New runs default to occupancy_linear; resume inherits checkpoint architecture')
    p.add_argument('--mask-in-chans', type=int, default=None,
                   help='Positive multiple of 4; new runs default to 16')
    p.add_argument('--steps', type=int, default=30000, help='Total optimizer steps, including resumed steps')
    p.add_argument('--extend-training', action='store_true',
                   help='Allow a larger resume step budget; preserve original LR decay and floor')
    p.add_argument('--stop-after', type=int, help='Save and stop early without changing the LR schedule')
    p.add_argument('--batch-size', type=int, default=8, help='Per-rank microbatch size')
    p.add_argument('--grad-accum', type=int, default=1)
    p.add_argument('--act-training-replicas', type=int, default=1, help='Concurrent shared-parameter ACT heads per GPU; visual batch stays intact')
    p.add_argument('--chunk-size', type=int, default=50)
    p.add_argument('--n-action-steps', type=int, default=5)
    p.add_argument('--workers', type=int, default=4, help='DataLoader workers PER rank')
    p.add_argument('--max-open-files', type=int, default=8, help='HDF5 handle cache PER worker')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--learning-rate-scale', type=float, default=None,
                   help='Absolute multiplier of original LR schedule; resume inherits saved scale when omitted')
    p.add_argument('--backbone-lr', type=float, default=None,
                   help='ResNet backbone learning rate; projection retains --lr')
    p.add_argument('--weight-decay', type=float, default=1e-10)
    p.add_argument('--warmup-steps', type=int, default=1000)
    p.add_argument('--min-lr-ratio', type=float, default=.025)
    p.add_argument('--grad-clip', type=float, default=10.)
    p.add_argument('--precision', choices=['bf16', 'fp32'], default='bf16')
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--eval-every', type=int, default=500)
    p.add_argument('--save-every', type=int, default=1000)
    p.add_argument('--val-max-samples', type=int, default=4096, help='0 evaluates all validation frames')
    p.add_argument('--action-eval-samples', type=int, default=64, help='0 skips costly sampled-action metrics')
    a = p.parse_args(argv)
    if a.act_gripper_mask and (a.policy_type != 'act_sam' or not a.act_native_spatial):
        p.error('--act-gripper-mask requires native spatial act_sam')
    if a.act_native_spatial and (a.policy_type != 'act_sam' or a.act_fusion_type != 'official_joint' or min(a.act_image_size) < 32):
        p.error('Native spatial ACT requires official_joint and positive input dimensions >=32')
    if a.act_training_replicas < 1 or a.batch_size % a.act_training_replicas:
        p.error('ACT replica count must be positive and divide per-rank batch')
    if a.act_training_replicas > 1 and (a.policy_type != 'act_sam' or a.device != 'cuda'):
        p.error('Parallel ACT heads require ACT on CUDA')
    if a.act_init_checkpoint and (a.resume or a.teacher_checkpoint):
        p.error('--act-init-checkpoint is mutually exclusive with --resume and --teacher-checkpoint')
    if a.extend_training and not a.resume:
        p.error('--extend-training requires --resume')
    if a.mask_in_chans is not None and (a.mask_in_chans <= 0 or a.mask_in_chans % 4):
        p.error('mask-in-chans must be positive and divisible by 4')
    for key in ('steps', 'batch_size', 'grad_accum', 'chunk_size', 'n_action_steps', 'max_open_files',
                'log_every', 'eval_every', 'save_every'):
        if getattr(a, key) < 1:
            p.error(f'{key} must be positive')
    if a.workers < 0 or a.warmup_steps < 0 or a.val_max_samples < 0 or a.action_eval_samples < 0:
        p.error('workers, warmup and evaluation sample limits must be nonnegative')
    if not 0 <= a.min_lr_ratio <= 1 or a.lr <= 0 or a.grad_clip <= 0 or a.weight_decay < 0:
        p.error('Invalid optimizer parameters')
    if a.learning_rate_scale is not None and (not math.isfinite(a.learning_rate_scale) or not 0 < a.learning_rate_scale <= 1):
        p.error('learning-rate-scale must be finite and in (0,1]')
    if a.backbone_lr is not None and (not math.isfinite(a.backbone_lr) or a.backbone_lr <= 0):
        p.error('backbone-lr must be finite and positive')
    if not math.isfinite(a.latent_kl_weight) or a.latent_kl_weight < 0:
        p.error('latent-kl-weight must be finite and nonnegative')
    if a.n_action_steps > a.chunk_size:
        p.error('n-action-steps exceeds chunk-size')
    if a.stop_after is not None and not 1 <= a.stop_after <= a.steps:
        p.error('stop-after must be in [1, steps]')
    if a.policy_type == 'direct_action_motion':
        if a.resume or a.teacher_checkpoint or a.base_checkpoint:
            p.error('Direct motion experiment is new initialization; no resume/teacher/base checkpoint')
        if a.chunk_size != 5 or a.n_action_steps != 5:
            p.error('Direct motion requires chunk-size=5 and n-action-steps=5')
        if any(getattr(a,k) is not None for k in ('vision_backend','resnet_pretrained','resnet_freeze','resnet_variant','resnet_feature_stage','vision_grid_size','vision_input_normalization')):
            p.error('Direct motion uses fixed ImageNet ResNet-50, unfrozen; omit backend overrides')
    elif a.policy_type in ('vision_mask_flow','act_sam'):
        if a.act_init_checkpoint and a.policy_type != 'act_sam':
            p.error('--act-init-checkpoint requires --policy-type act_sam')
        if a.policy_type == 'act_sam' and a.action_eval_samples < 1:
            p.error('ACT checkpoint selection requires positive --action-eval-samples')
        if a.base_checkpoint or (a.resume and a.teacher_checkpoint):
            p.error('Student uses either --teacher-checkpoint or --resume, never base/teacher resume')
        if not a.resume and not a.teacher_checkpoint and not (a.policy_type == 'act_sam' and a.act_init_checkpoint):
            p.error('--teacher-checkpoint is required for a new student run')
    elif a.teacher_checkpoint:
        p.error('--teacher-checkpoint requires --policy-type vision_mask_flow')
    elif any(getattr(a, key) is not None for key in (
            'vision_backend', 'resnet_variant', 'resnet_feature_stage', 'resnet_pretrained',
            'resnet_freeze', 'vision_grid_size', 'vision_input_normalization')):
        p.error('Vision backend options require --policy-type vision_mask_flow')
    elif not a.resume and not a.base_checkpoint:
        p.error('--base-checkpoint is required for a new run')
    return a


def resolve_mask_architecture(args, checkpoint_config=None):
    """Resolve omitted flags; resume must retain the saved architecture."""
    if getattr(args, 'policy_type', None) == 'direct_action_motion':
        if args.mask_fusion_type not in (None, 'sam_dense') or args.mask_in_chans not in (None,16):
            raise ValueError('Direct motion requires sam_dense/16')
        args.mask_fusion_type, args.mask_in_chans = 'sam_dense', 16
        return
    if getattr(args, 'policy_type', 'mask_smolvla') in ('vision_mask_flow','act_sam'):
        if checkpoint_config is None:
            if args.resume:
                from vision_arm.vision_mask_flow.configuration import VisionMaskFlowConfig
                if args.policy_type == 'act_sam':
                    from vision_arm.act_sam.configuration import ACTSamConfig
                    checkpoint_config = ACTSamConfig.from_pretrained(args.resume)
                else:
                    checkpoint_config = VisionMaskFlowConfig.from_pretrained(args.resume)
            elif args.policy_type == 'act_sam' and args.act_init_checkpoint:
                from vision_arm.act_sam.configuration import ACTSamConfig
                checkpoint_config = ACTSamConfig.from_pretrained(args.act_init_checkpoint)
            else:
                from types import SimpleNamespace
                data = json.loads((Path(args.teacher_checkpoint) / 'config.json').read_text())
                if data.get('type') != 'mask_smolvla' or data.get('mask_fusion_type') != 'sam_dense':
                    raise ValueError('Student initialization requires a sam_dense teacher')
                checkpoint_config = SimpleNamespace(**data)
        for key in ('mask_fusion_type', 'mask_in_chans'):
            requested = getattr(args, key, None)
            stored = getattr(checkpoint_config, key)
            if requested is not None and requested != stored:
                raise ValueError(f'Student architecture differs: {key}')
            setattr(args, key, stored)
        for key in ('chunk_size', 'n_action_steps'):
            # ACT warm-start transfers only the teacher visual/mask modules; its action head is freshly initialized.
            if args.policy_type == 'act_sam' and not args.resume:
                continue
            if getattr(args, key) != getattr(checkpoint_config, key):
                raise ValueError(f'Student must preserve teacher/resume {key}')
        return
    if args.resume and checkpoint_config is None:
        from vision_arm.smolvla.configuration_mask_smolvla import MaskSmolVLAConfig
        checkpoint_config = MaskSmolVLAConfig.from_pretrained(args.resume)
    for key, default in (('mask_fusion_type', 'occupancy_linear'), ('mask_in_chans', 16)):
        requested = getattr(args, key, None)
        stored = getattr(checkpoint_config, key, default)
        if args.resume and requested is not None and requested != stored:
            raise ValueError(f'Resume architecture differs: {key}; mask warm-start is unsupported')
        setattr(args, key, stored if args.resume or requested is None else requested)


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state(device):
    return dict(python=random.getstate(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)


def restore_rng(state, device):
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'], device)


def reduce_sum(value, world):
    if world > 1:
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value


def autocast(args, device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16) if args.precision == 'bf16' else nullcontext()


def build_policy(args, manifest, device):
    if args.policy_type == 'act_sam':
        from vision_arm.act_sam.training import build_act_policy
        return build_act_policy(args, manifest, device)
    if args.policy_type == 'direct_action_motion':
        from vision_arm.direct_action_motion.training import build_direct_policy
        return build_direct_policy(args, manifest, device)
    if getattr(args, 'policy_type', 'mask_smolvla') in ('vision_mask_flow','act_sam'):
        from vision_arm.vision_mask_flow.training import build_student_policy
        return build_student_policy(args, manifest, device)
    from lerobot.configs import FeatureType, PolicyFeature
    from vision_arm.smolvla.modeling_mask_smolvla import MaskSmolVLAPolicy
    from vision_arm.smolvla.processor_mask_smolvla import make_mask_smolvla_pre_post_processors
    if args.policy_type == 'act_sam' and args.act_init_checkpoint and not args.resume:
        from vision_arm.act_sam.training import build_act_policy
        return build_act_policy(args, manifest, device)
    if args.resume:
        # Explicit config device avoids saving cuda:0 on one rank and reusing it on all ranks.
        from vision_arm.smolvla.configuration_mask_smolvla import MaskSmolVLAConfig
        cfg = MaskSmolVLAConfig.from_pretrained(args.resume)
        resolve_mask_architecture(args, cfg)
        cfg.device = str(device)
        policy = MaskSmolVLAPolicy.from_pretrained(args.resume, config=cfg)
    else:
        resolve_mask_architecture(args)
        policy = MaskSmolVLAPolicy.from_base_pretrained(
            args.base_checkpoint, mask_camera=CAMERA, device=str(device),
            input_features={CAMERA: PolicyFeature(FeatureType.VISUAL, (3, *manifest['image_hw'])),
                            'observation.state': PolicyFeature(FeatureType.STATE, (9,))},
            output_features={'action': PolicyFeature(FeatureType.ACTION, (7,))},
            chunk_size=args.chunk_size, n_action_steps=args.n_action_steps,
            freeze_vision_encoder=True, train_expert_only=True, train_state_proj=True,
            allow_empty_valid_mask=True, require_valid_mask=True,
            adapt_to_pi_aloha=False, use_delta_joint_actions_aloha=False,
            empty_cameras=0, compile_model=False,
            mask_fusion_type=args.mask_fusion_type, mask_in_chans=args.mask_in_chans,
        )
    if policy.config.max_state_dim < 9 or policy.config.max_action_dim < 7:
        raise ValueError('Base checkpoint has insufficient state/action dimensions')
    stats = {k: {field: torch.tensor(v[field], dtype=torch.float32) for field in ('mean', 'std')}
             for k, v in manifest['normalization'].items()}
    pre, post = make_mask_smolvla_pre_post_processors(policy.config, stats)
    return policy, pre, post, stats


def validation_indices(size, limit, seed):
    if limit == 0 or limit >= size:
        return list(range(size))
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(size, generator=generator)[:limit].sort().values.tolist()


@torch.no_grad()
def evaluate(policy, pre, dataset, args, device, rank, world, stats):
    """Unpadded rank shards; only one final all-reduce, even when ranks have no batches."""
    indices = validation_indices(len(dataset), args.val_max_samples, args.seed + 99)
    action_ids = set(indices[:args.action_eval_samples])
    local_indices = indices[rank::world]
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=local_indices, num_workers=0)
    totals = torch.zeros(5 + 7, dtype=torch.float64, device=device)
    view_totals = torch.zeros((8,5),dtype=torch.float64,device=device)
    act_totals = {k:torch.zeros((),dtype=torch.float64,device=device) for k in ('action_l1','latent_kl','weighted_total_loss','translation_l1','rotation_l1','gripper_l1','posterior_mu_abs','posterior_std')} if args.policy_type=='act_sam' else {}
    was_training = policy.training
    policy.eval()
    # Fixed evaluation randomness does not consume the training RNG stream.
    with torch.random.fork_rng(devices=[device.index] if device.type == 'cuda' else []):
        torch.manual_seed(args.seed + 1000 + rank)
        offset = 0
        for raw in loader:
            batch_ids = local_indices[offset:offset + len(raw['action'])]
            offset += len(batch_ids)
            batch = pre(raw)
            with autocast(args, device):
                losses, details = policy(batch, reduction='none')
            if args.policy_type == 'act_sam':
                for k,v in details.items():act_totals[k] = act_totals.get(k,0) + v.double().sum()
            totals[0] += losses.double().sum()
            totals[1] += len(losses)
            totals[2] += (raw['observation.target_mask'].flatten(1).sum(1) == 0).sum().to(device)
            for j,view in enumerate(raw.get('view_id',[])):
                if view in [f'V{i}' for i in range(8)]:
                    vi=int(view[1:])
                    view_totals[vi,0]+=losses[j].double()
                    view_totals[vi,1]+=1
                    if 'observation.gripper_mask' in raw:
                        gm=raw['observation.gripper_mask'][j]
                        view_totals[vi,2]+=(gm.sum()==0).double()
                        view_totals[vi,3]+=gm.sum().double()
                        view_totals[vi,4]+=1
            selected = [i for i, index in enumerate(batch_ids) if index in action_ids]
            if selected:
                b = {k: v[selected] if torch.is_tensor(v) and v.ndim and v.shape[0] == len(losses) else v
                     for k, v in batch.items()}
                with autocast(args, device):
                    predicted = policy.predict_action_chunk(b).float()
                mean, std = (stats['action'][k].to(device) for k in ('mean', 'std'))
                predicted = predicted * std + mean
                target = raw['action'][selected].to(device)
                valid = ~raw['action_is_pad'][selected].to(device)
                diff = predicted - target
                totals[3] += ((diff ** 2) * valid[..., None]).sum().double()
                totals[4] += valid.sum()
                totals[5:] += (diff.abs() * valid[..., None]).sum((0, 1)).double()
    reduce_sum(totals, world)
    reduce_sum(view_totals,world)
    policy.train(was_training)
    result = {'val/flow_loss': (totals[0] / totals[1]).item(),
              'val/samples': totals[1].item(), 'val/empty_mask_fraction': (totals[2] / totals[1]).item()}
    for vi in range(8):
        if view_totals[vi,1]>0:
            result[f'val/view/V{vi}/loss']=(view_totals[vi,0]/view_totals[vi,1]).item()
            if view_totals[vi,4]>0:
                result[f'val/view/V{vi}/gripper_mask_empty_fraction']=(view_totals[vi,2]/view_totals[vi,4]).item()
                result[f'val/view/V{vi}/gripper_mask_area_pixels']=(view_totals[vi,3]/view_totals[vi,4]).item()
    if totals[4] > 0:
        result['val/action_mse'] = (totals[3] / (totals[4] * 7)).item()
        for name, value in zip(('dx', 'dy', 'dz', 'drx', 'dry', 'drz', 'gripper'), totals[5:] / totals[4]):
            result['val/action_mae_' + name] = value.item()
    if args.policy_type == 'direct_action_motion':
        result['val/direct_action_loss'] = result.pop('val/flow_loss')
    if args.policy_type == 'act_sam':
        result['val/weighted_total_loss'] = result.pop('val/flow_loss')
        for k,v in act_totals.items():
            reduce_sum(v,world);result['val/posterior_'+k] = (v/totals[1]).item()
        if 'val/action_mse' in result:result['val/prior_z0_action_mse'] = result.pop('val/action_mse')
    return result


# Same schedule, batch stream, split and precision are required for exact continuation.
RESUME_KEYS = ('steps', 'batch_size', 'grad_accum', 'chunk_size', 'n_action_steps', 'lr', 'weight_decay',
               'warmup_steps', 'min_lr_ratio', 'grad_clip', 'precision', 'seed', 'device',
               'val_max_samples', 'action_eval_samples')


def resolve_resume_schedule(args, saved):
    """A larger budget never rewarms or stretches the original cosine schedule."""
    if saved is None:
        return args.steps
    if saved['args'].get('backbone_lr') != getattr(args, 'backbone_lr', None):
        raise ValueError('Resume setting differs: backbone_lr')
    for key in RESUME_KEYS:
        if saved['args'][key] != getattr(args, key):
            if key == 'steps' and args.extend_training and args.steps > saved['args']['steps']:
                continue
            raise ValueError(f'Resume setting differs: {key}')
    return saved['args'].get('schedule_steps', saved['args']['steps'])


def optimizer_parameter_groups(policy, args):
    """Keep legacy optimizer layout unless explicitly tuning the ResNet backbone."""
    backbone_lr = getattr(args, 'backbone_lr', None)
    trainable = [p for p in policy.parameters() if p.requires_grad]
    if backbone_lr is None:
        return trainable
    if getattr(policy.config, 'vision_backend', None) != 'resnet50':
        raise ValueError('backbone-lr requires the ResNet backend')
    backbone = [p for p in policy.model.resnet_encoder.backbone.parameters() if p.requires_grad]
    if not backbone:
        raise ValueError('backbone-lr requires an unfrozen backbone')
    ids = {id(p) for p in backbone}
    return [{'params': [p for p in trainable if id(p) not in ids], 'lr': args.lr},
            {'params': backbone, 'lr': backbone_lr}]


def learning_rate_multiplier(step, args):
    scale = getattr(args, 'learning_rate_scale', None)
    scale = 1. if scale is None else scale
    if args.warmup_steps and step < args.warmup_steps:
        return scale * (step + 1) / args.warmup_steps
    progress = min(1., max(0., (step-args.warmup_steps) / max(1, args.schedule_steps-args.warmup_steps)))
    return scale * (args.min_lr_ratio + (1-args.min_lr_ratio) * .5 * (1+math.cos(math.pi*progress)))


def save_checkpoint(policy, pre, post, optimizer, scheduler, args, output, state, device, rank, world, stats):
    local_rng = rng_state(device)
    rngs = [None] * world
    if world > 1:
        dist.all_gather_object(rngs, local_rng)
    else:
        rngs[0] = local_rng
    if rank == 0:
        dest = output / 'checkpoints' / f'step-{state["step"]:08d}'
        temp = dest.with_name(dest.name + '.partial')
        if dest.exists() or temp.exists():
            raise FileExistsError(f'Checkpoint already exists: {dest}')
        temp.mkdir(parents=True)
        policy.save_pretrained(temp)
        pre.save_pretrained(temp)
        post.save_pretrained(temp)
        torch.save(stats, temp / 'normalization_stats.pt')
        torch.save(dict(**state, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        rngs=rngs, world_size=world, args=vars(args)), temp / 'trainer_state.pt')
        (temp / 'COMPLETE').write_text('Model, processors, optimizer, scheduler and per-rank RNG saved.\n')
        temp.rename(dest)
        latest = output / 'latest.json.tmp'
        latest.write_text(json.dumps({'checkpoint': str(dest.resolve()), 'step': state['step']}) + '\n')
        latest.replace(output / 'latest.json')
    if world > 1:
        dist.barrier()


def main(argv=None):
    args = arguments(argv)
    rank, world, local_rank = (int(os.environ.get(k, default)) for k, default in
                               [('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0')])
    if args.device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable; use --device cpu only for smoke tests')
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
        if args.precision == 'bf16' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('GPU does not support bf16; select --precision fp32')
    else:
        device = torch.device('cpu')
    if world > 1:
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo')
    writer = None
    train_set = val_set = None
    parallel_heads = None
    try:
        seed_all(args.seed)
        manifest = json.loads(Path(args.manifest).read_text())
        if args.policy_type == 'act_sam' and manifest.get('action_target') == 'chunk_anchor_camera_v1' and manifest.get('multiview_provenance',{}).get('version') != 'earlyclose-eight-view-anchor-v2':
            raise ValueError('ACT camera-frame training requires the anchor-camera earlyclose eight-view manifest')
        manifest_hash = digest(args.manifest)
        output = Path(args.output).resolve()
        saved = None
        if args.resume:
            if not (Path(args.resume) / 'COMPLETE').is_file():
                raise ValueError('Resume requires a complete checkpoint, not a partial write')
            saved = torch.load(Path(args.resume) / 'trainer_state.pt', weights_only=True, map_location='cpu')
            if saved['manifest_sha256'] != manifest_hash or saved['world_size'] != world:
                raise ValueError('Resume manifest or world size differs')
            resolve_resume_schedule(args, saved)
            if saved['args'].get('policy_type', 'mask_smolvla') != args.policy_type:
                raise ValueError('Resume policy type differs; teacher initialization is not resume')
            if Path(saved['args']['output']).resolve() != output:
                raise ValueError('Resume into the same output directory')
            if saved['step'] >= (args.stop_after or args.steps):
                raise ValueError('No remaining requested steps')
            # Refuse branching back into a newer existing run/checkpoint directory.
            latest = json.loads((output / 'latest.json').read_text())
            if Path(latest['checkpoint']).resolve() != Path(args.resume).resolve():
                raise ValueError('Resume the latest checkpoint to avoid overwriting a newer run')
        elif rank == 0 and output.exists():
            raise FileExistsError('Output exists; use --resume or a new run directory')
        # Resolve before writing metadata or constructing any policy.
        args.schedule_steps = resolve_resume_schedule(args, saved)
        if args.learning_rate_scale is None:
            args.learning_rate_scale = saved['args'].get('learning_rate_scale', 1.) if saved else 1.
        resolve_mask_architecture(args)
        if rank == 0:
            output.mkdir(parents=True, exist_ok=bool(args.resume))
            (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
            (output / 'run.json').write_text(json.dumps(dict(args=vars(args), world_size=world,
                global_batch_size=args.batch_size * args.grad_accum * world,
                manifest_sha256=manifest_hash), indent=2) + '\n')
        if world > 1:
            dist.barrier()
        dataset_class = WristDataset
        if args.policy_type == 'direct_action_motion':
            from vision_arm.direct_action_motion.training import MotionWristDataset
            dataset_class = MotionWristDataset
        ds_kwargs={'require_gripper_mask':args.act_gripper_mask} if args.policy_type=='act_sam' else {}
        train_set = dataset_class(manifest, 'train', args.chunk_size, args.max_open_files, **ds_kwargs)
        val_set = dataset_class(manifest, 'val', args.chunk_size, args.max_open_files, **ds_kwargs)
        # drop_last avoids padded/duplicated DistributedSampler examples and partial microbatches.
        sampler_class = BatchOffsetDistributedSampler
        if args.policy_type == 'direct_action_motion':
            from vision_arm.direct_action_motion.training import MotionBalancedSampler
            sampler_class = MotionBalancedSampler
        sampler = sampler_class(train_set, batch_size=args.batch_size,
                                     num_replicas=world, rank=rank, shuffle=True,
                                     seed=args.seed, drop_last=True)
        generator = torch.Generator()
        loader = DataLoader(train_set, batch_size=args.batch_size, sampler=sampler, drop_last=True,
                            num_workers=args.workers, pin_memory=device.type == 'cuda', generator=generator,
                            **({'multiprocessing_context': 'spawn', 'prefetch_factor': 2} if args.workers else {}))
        if not len(loader):
            raise ValueError('Not enough training frames for one full batch per rank')
        policy, pre, post, stats = build_policy(args, manifest, device)
        optimizer = torch.optim.AdamW(optimizer_parameter_groups(policy, args),
                                      lr=args.lr, weight_decay=args.weight_decay)
        def lr_multiplier(step):
            return learning_rate_multiplier(step, args)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
        step, epoch, batch_offset, best = 0, 0, 0, float('inf')
        if saved:
            optimizer.load_state_dict(saved['optimizer'])
            scheduler.load_state_dict(saved['scheduler'])
            step, epoch, batch_offset, best = (saved[k] for k in ('step', 'epoch', 'batch_offset', 'best_val'))
            # Apply an explicitly changed scale before the first resumed update.
            # Scheduler base_lrs remain original, so later resumes do not compound it.
            if args.learning_rate_scale != saved['args'].get('learning_rate_scale', 1.):
                rates = [base * lr_multiplier(step) for base in scheduler.base_lrs]
                for group, rate in zip(optimizer.param_groups, rates):
                    group['lr'] = rate
                scheduler._last_lr = rates
                if rank == 0:
                    print(json.dumps(dict(resume_step=step, learning_rate_scale=args.learning_rate_scale, learning_rates=rates)), flush=True)
        model = DDP(policy, device_ids=[local_rank] if device.type == 'cuda' else None,
                    broadcast_buffers=False, find_unused_parameters=True) if world > 1 else policy
        policy.train()
        if args.act_training_replicas > 1:
            from vision_arm.act_sam.parallel_training import ParallelACTHeads
            parallel_heads = ParallelACTHeads(policy.model.act, args.act_training_replicas, device)
            policy._training_act_executor = parallel_heads
        if saved:
            restore_rng(saved['rngs'][rank], device)
        else:
            seed_all(args.seed + rank)
        if rank == 0:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(str(output / 'tensorboard'), purge_step=step+1 if saved else None)
            writer.add_text('configuration', json.dumps(vars(args), indent=2), step)
            writer.add_text('configuration/gradient_norm_convention','grad_norm_pre_clip is the global norm returned before clipping; grad_norm_post_clip is measured after clipping.',step)
            writer.add_scalar('model/total_parameters', sum(p.numel() for p in policy.parameters()), step)
            writer.add_scalar('model/trainable_parameters', sum(p.numel() for p in policy.parameters() if p.requires_grad), step)
            writer.add_scalar('model/mask_parameters', sum(p.numel() for p in policy.model.mask_fusion.parameters()), step)
            if args.policy_type == 'vision_mask_flow':
                for name, module in policy.model.named_children():
                    writer.add_scalar('model/module_parameters/' + name, sum(p.numel() for p in module.parameters()), step)
            writer.add_scalar('configuration/world_size', world, step)
            if args.policy_type == 'act_sam':
                writer.add_text('configuration/act_fusion_type', policy.config.act_fusion_type, step)
            writer.add_scalar('configuration/act_training_replicas', args.act_training_replicas, step)
            writer.add_scalar('configuration/workers_per_rank', args.workers, step)
            writer.add_scalar('configuration/omp_threads_per_rank', int(os.environ.get('OMP_NUM_THREADS', '1')), step)
            writer.add_scalar('configuration/global_batch_size', args.batch_size * args.grad_accum * world, step)
            print(f'world_size={world} global_batch={args.batch_size*world*args.grad_accum} '
                  f'train_frames={len(train_set)} val_frames={len(val_set)}', flush=True)
        def new_iterator():
            sampler.set_epoch(epoch)
            sampler.start_batch = batch_offset
            generator.manual_seed(args.seed + epoch)
            return iter(loader)
        iterator = new_iterator()
        interval = torch.zeros(4, dtype=torch.float64, device=device)
        view_interval=torch.zeros((8,5),dtype=torch.float64,device=device)
        interval_start = time.monotonic()
        end = args.stop_after or args.steps
        act_interval = {}
        data_load_seconds = 0.
        while step < end:
            optimizer.zero_grad(set_to_none=True)
            lr_used = optimizer.param_groups[0]['lr']
            for micro in range(args.grad_accum):
                load_start=time.monotonic()
                try:
                    raw = next(iterator)
                except StopIteration:
                    epoch += 1
                    batch_offset = 0
                    iterator = new_iterator()
                    raw = next(iterator)
                data_load_seconds += time.monotonic()-load_start
                batch_offset += 1
                batch = pre(raw)
                sync = model.no_sync() if world > 1 and micro+1 < args.grad_accum else nullcontext()
                with sync, autocast(args, device):
                    per_sample, details = model(batch, reduction='none')
                    loss = per_sample.mean() / args.grad_accum
                    if not torch.isfinite(loss):
                        raise RuntimeError('Nonfinite loss')
                    loss.backward()
                if args.policy_type == 'act_sam':
                    for k,v in details.items():act_interval[k] = act_interval.get(k,0) + v.double().sum()
                interval[0] += per_sample.detach().double().sum()
                interval[1] += len(per_sample)
                interval[2] += (raw['observation.target_mask'].flatten(1).sum(1) == 0).sum().to(device)
                for j,view in enumerate(raw.get('view_id',[])):
                    if view in [f'V{i}' for i in range(8)]:
                        vi=int(view[1:])
                        view_interval[vi,0]+=per_sample[j].detach().double()
                        view_interval[vi,1]+=1
                        if 'observation.gripper_mask' in raw:
                            gm=raw['observation.gripper_mask'][j]
                            view_interval[vi,2]+=(gm.sum()==0).double()
                            view_interval[vi,3]+=gm.sum().double()
                            view_interval[vi,4]+=1
                interval[3] += raw['action_is_pad'].double().mean().to(device) * len(per_sample)
            if args.policy_type == 'direct_action_motion':
                invalid = [name for name, parameter in policy.named_parameters()
                           if parameter.requires_grad and (parameter.grad is None or not torch.isfinite(parameter.grad).all())]
                if invalid:
                    raise RuntimeError('Direct model missing/nonfinite gradients: ' + str(invalid))
            mask_grads = [p.grad.detach().float().norm() for p in policy.model.mask_fusion.parameters()
                          if p.grad is not None]
            mask_norm = torch.stack(mask_grads).norm().item() if mask_grads else 0.
            log_step = (step + 1) % args.log_every == 0 or step + 1 == end
            # Capture before clipping/optimizer update; DDP has synchronized gradients.
            mask_layer_metrics = {}
            if log_step and rank == 0:
                if args.policy_type == 'vision_mask_flow':
                    for name in ('condition_encoder', 'prefix_adapters', 'state_proj', 'action_expert'):
                        gradients = [p.grad.detach().float().norm() for p in getattr(policy.model, name).parameters()
                                     if p.grad is not None]
                        mask_layer_metrics['train/' + name + '_grad_norm'] = (
                            torch.stack(gradients).norm().item() if gradients else 0.)
                if args.policy_type in ('direct_action_motion','act_sam'):
                    for name, module in policy.model.named_children():
                        gradients = [p.grad.detach().float().norm() for p in module.parameters() if p.grad is not None]
                        mask_layer_metrics['train/' + name + '_grad_norm'] = torch.stack(gradients).norm().item() if gradients else 0.
                for name, parameter in policy.model.mask_fusion.named_parameters():
                    if parameter.ndim >= 2 and parameter.grad is not None:
                        mask_layer_metrics['train/mask_layer_grad_norm/' + name] = parameter.grad.detach().float().norm().item()
            grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip, error_if_nonfinite=True)
            post_norms=[p.grad.detach().float().norm() for p in policy.parameters() if p.grad is not None]
            grad_norm_post=torch.stack(post_norms).norm() if post_norms else torch.zeros((),device=device)
            clip_ratio=min(1.,float(args.grad_clip/(float(grad_norm)+1e-12)))
            optimizer.step()
            scheduler.step()
            step += 1
            if step % args.log_every == 0 or step == end:
                totals = reduce_sum(interval.clone(), world)
                view_totals=reduce_sum(view_interval.clone(),world)
                elapsed = torch.tensor(time.monotonic()-interval_start, device=device)
                if world > 1:
                    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                metrics = {'train/flow_loss': (totals[0]/totals[1]).item(),
                           'train/lr': lr_used, 'train/grad_norm': float(grad_norm),
                           'train/grad_norm_pre_clip': float(grad_norm),
                           'train/grad_norm_post_clip': float(grad_norm_post),
                           'train/gradient_clip_scale': clip_ratio,
                           'train/gradient_was_clipped': float(float(grad_norm)>args.grad_clip),
                           'train/mask_grad_norm': mask_norm,
                           'train/empty_mask_fraction': (totals[2]/totals[1]).item(),
                           'train/padding_fraction': (totals[3]/totals[1]).item(),
                           'performance/samples_per_second': totals[1].item()/elapsed.item(),
                           'train/epoch': epoch + batch_offset/len(loader)}
                if args.policy_type == 'direct_action_motion':
                    metrics['train/direct_action_loss'] = metrics.pop('train/flow_loss')
                if args.policy_type == 'act_sam':
                    metrics['train/weighted_total_loss']=metrics.pop('train/flow_loss')
                    for vi in range(8):
                        if view_totals[vi,1]>0:
                            metrics[f'train/view/V{vi}/loss']=(view_totals[vi,0]/view_totals[vi,1]).item()
                            if view_totals[vi,4]>0:
                                metrics[f'train/view/V{vi}/gripper_mask_empty_fraction']=(view_totals[vi,2]/view_totals[vi,4]).item()
                                metrics[f'train/view/V{vi}/gripper_mask_area_pixels']=(view_totals[vi,3]/view_totals[vi,4]).item()
                    for k,v in act_interval.items():
                        reduce_sum(v,world);metrics['train/'+k]=(v/totals[1]).item()
                    metrics['performance/data_load_seconds']=data_load_seconds
                    act_interval={};data_load_seconds=0.
                if args.backbone_lr is not None:
                    metrics['train/backbone_lr'] = lr_used * args.backbone_lr / args.lr
                if device.type == 'cuda':
                    memory = torch.tensor(torch.cuda.max_memory_allocated(device)/1024**3, device=device)
                    if world > 1:
                        dist.all_reduce(memory, op=dist.ReduceOp.MAX)
                    metrics['performance/peak_gpu_memory_gib'] = memory.item()
                if rank == 0:
                    metrics.update(mask_layer_metrics)
                    for k, v in metrics.items():
                        writer.add_scalar(k, v, step)
                    print(json.dumps(dict(step=step, **metrics)), flush=True)
                interval.zero_()
                view_interval.zero_()
                interval_start = time.monotonic()
            improved = False
            if step % args.eval_every == 0 or step == end:
                metrics = evaluate(policy, pre, val_set, args, device, rank, world, stats)
                if rank == 0:
                    for k, v in metrics.items():
                        writer.add_scalar(k, v, step)
                    print(json.dumps(dict(step=step, **metrics)), flush=True)
                current_val = metrics[{'direct_action_motion':'val/direct_action_loss','act_sam':'val/prior_z0_action_mse'}.get(args.policy_type,'val/flow_loss')]
                improved = math.isfinite(current_val) and current_val < best
                if improved:
                    best = current_val
            if step % args.save_every == 0 or step == end or improved:
                save_checkpoint(policy, pre, post, optimizer, scheduler, args, output,
                    dict(step=step, epoch=epoch, batch_offset=batch_offset, best_val=best,
                         manifest_sha256=manifest_hash), device, rank, world, stats)
                if improved and rank == 0:
                    best_path = output / 'best.json.tmp'
                    best_path.write_text(json.dumps(dict(
                        checkpoint=str(output / 'checkpoints' / f'step-{step:08d}'),
                        step=step, **({'selection_metric':'prior_z0_action_mse','best_val':best} if args.policy_type=='act_sam' else {'val_flow_loss':best}))) + '\n')
                    best_path.replace(output / 'best.json')
            if writer:
                writer.flush()
        if rank == 0:
            print(f'Finished at optimizer step {step}; TensorBoard: {output / "tensorboard"}', flush=True)
    finally:
        if parallel_heads:
            parallel_heads.close()
        if writer:
            writer.close()
        if train_set:
            train_set.close()
        if val_set:
            val_set.close()
        if dist.is_initialized():
            dist.destroy_process_group()
