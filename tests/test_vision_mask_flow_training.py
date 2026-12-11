"""Shared-trainer CPU/DDP save, optimizer resume, and deterministic continuation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
import torch
from safetensors.torch import load_file
from test_wrist_training import collection
from vision_arm.training.wrist_data import prepare_manifest


def launch(args, ranks=1):
    worker = Path(__file__).with_name('vision_mask_flow_training_worker.py')
    cmd = [sys.executable]
    if ranks > 1:
        cmd += ['-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={ranks}']
    result = subprocess.run(cmd + [str(worker)] + list(map(str, args)),
        env=dict(os.environ, OMP_NUM_THREADS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1'),
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=240)
    assert result.returncode == 0, result.stdout
    return result.stdout


@pytest.mark.parametrize('ranks', [1, 2])
def test_student_training_and_resume(tmp_path, ranks):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    manifest = tmp_path / 'manifest.json'
    prepare_manifest(collection(tmp_path), manifest, val_fraction=.25)
    teacher = tmp_path / 'teacher'
    launch(['--make-teacher', teacher, manifest])
    common = ['--policy-type', 'vision_mask_flow', '--manifest', manifest, '--device', 'cpu',
              '--precision', 'fp32', '--steps', 2, '--batch-size', 2, '--grad-accum', 2,
              '--chunk-size', 3, '--n-action-steps', 2, '--workers', 0, '--warmup-steps', 1,
              '--log-every', 1, '--eval-every', 1, '--save-every', 2, '--val-max-samples', 5,
              '--action-eval-samples', 2]
    resumed, continuous = tmp_path / 'resumed', tmp_path / 'continuous'
    launch(common + ['--teacher-checkpoint', teacher, '--output', resumed, '--stop-after', 1], ranks)
    checkpoint = resumed / 'checkpoints/step-00000001'
    state = torch.load(checkpoint / 'trainer_state.pt', weights_only=True)
    assert state['world_size'] == ranks and len(state['rngs']) == ranks
    assert state['optimizer']['state']
    launch(common + ['--resume', checkpoint, '--output', resumed], ranks)
    launch(common + ['--teacher-checkpoint', teacher, '--output', continuous], ranks)
    # Step 1 of continuous training is validation-only, outside periodic save.
    assert (continuous / 'checkpoints/step-00000001/COMPLETE').is_file()
    for run in (continuous, resumed):
        best = json.loads((run / 'best.json').read_text())
        best_checkpoint = Path(best['checkpoint'])
        assert (best_checkpoint / 'COMPLETE').is_file()
        best_state = torch.load(best_checkpoint / 'trainer_state.pt', weights_only=True)
        assert best_state['best_val'] == best['val_flow_loss']
    a = load_file(str(resumed / 'checkpoints/step-00000002/model.safetensors'))
    b = load_file(str(continuous / 'checkpoints/step-00000002/model.safetensors'))
    assert a.keys() == b.keys()
    for name in a:
        assert torch.equal(a[name], b[name]), name
    events = EventAccumulator(str(resumed / 'tensorboard')).Reload()
    for tag in ('train/condition_encoder_grad_norm', 'train/prefix_adapters_grad_norm',
                'train/mask_grad_norm', 'train/action_expert_grad_norm', 'val/action_mse'):
        assert tag in events.Tags()['scalars']
        assert all(torch.isfinite(torch.tensor(e.value)) for e in events.Scalars(tag))
        assert events.Scalars(tag)[-1].value > 0
    assert events.Scalars('configuration/world_size')[-1].value == ranks
    cfg = json.loads((checkpoint / 'config.json').read_text())
    assert cfg['type'] == 'vision_mask_flow'
    assert not (checkpoint / 'tokenizer').exists()
    report = json.loads((resumed / 'migration_report.json').read_text())['migration']
    assert report['source_keys'] == len(report['copied']) + len(report['dropped'])


def test_backbone_learning_rate_groups():
    from types import SimpleNamespace
    from torch import nn
    from vision_arm.training.wrist_trainer import optimizer_parameter_groups, resolve_resume_schedule
    policy = nn.Module()
    policy.config = SimpleNamespace(vision_backend='resnet50')
    policy.model = nn.Module()
    policy.model.resnet_encoder = nn.Module()
    encoder = policy.model.resnet_encoder
    encoder.backbone = nn.Linear(3, 4)
    encoder.projection = nn.Linear(4, 2)
    args = SimpleNamespace(lr=1e-4, backbone_lr=1e-5)
    groups = optimizer_parameter_groups(policy, args)
    assert {id(p) for p in groups[1]['params']} == {id(p) for p in encoder.backbone.parameters()}
    assert {id(p) for p in groups[0]['params']} == {id(p) for p in encoder.projection.parameters()}
    optimizer = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: .5)
    assert optimizer.param_groups[1]['lr'] == pytest.approx(5e-6)
    assert optimizer.param_groups[0]['lr'] == pytest.approx(5e-5)
    with pytest.raises(ValueError, match='backbone_lr'):
        resolve_resume_schedule(args, {'args': {'backbone_lr': None}})
    encoder.backbone.requires_grad_(False)
    with pytest.raises(ValueError, match='unfrozen'):
        optimizer_parameter_groups(policy, args)
    args.backbone_lr = None
    assert all(p.requires_grad for p in optimizer_parameter_groups(policy, args))




def test_resume_extension_keeps_original_schedule_floor():
    from types import SimpleNamespace
    from vision_arm.training.wrist_trainer import resolve_resume_schedule
    values = dict(batch_size=8, grad_accum=1, chunk_size=50, n_action_steps=5, lr=1e-4,
        weight_decay=1e-10, warmup_steps=1000, min_lr_ratio=.025, grad_clip=10.,
        precision='bf16', seed=42, device='cuda', val_max_samples=4096,
        action_eval_samples=64, backbone_lr=1e-5)
    args = SimpleNamespace(**values, steps=50000, extend_training=True, resume='checkpoint')
    saved = {'args': dict(values, steps=30000), 'schedule_steps': 30000}
    assert resolve_resume_schedule(args, saved) == 30000


def test_batch_offset_sampler_preserves_distributed_order():
    from torch.utils.data import TensorDataset
    from vision_arm.training.wrist_trainer import BatchOffsetDistributedSampler
    data = TensorDataset(torch.arange(37))
    full = BatchOffsetDistributedSampler(data, batch_size=3, num_replicas=2,
        rank=1, shuffle=True, seed=17, drop_last=True)
    full.set_epoch(4)
    expected = list(full)
    resumed = BatchOffsetDistributedSampler(data, batch_size=3, num_replicas=2,
        rank=1, shuffle=True, seed=17, drop_last=True)
    resumed.set_epoch(4)
    resumed.start_batch = 5
    assert list(resumed) == expected[15:]
