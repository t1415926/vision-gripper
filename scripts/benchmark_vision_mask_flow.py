#!/usr/bin/env python
"""Same-device alternating teacher/student CUDA timings and full-size checks."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import default_collate
from vision_arm.vision_mask_flow.modeling import VisionMaskFlowPolicy
from vision_arm.vision_mask_flow.configuration import VisionMaskFlowConfig
from vision_arm.vision_mask_flow.processor import make_vision_mask_flow_pre_post_processors
from vision_arm.smolvla.modeling_mask_smolvla import MaskSmolVLAPolicy
from vision_arm.smolvla.configuration_mask_smolvla import MaskSmolVLAConfig
from vision_arm.smolvla.processor_mask_smolvla import make_mask_smolvla_pre_post_processors
from vision_arm.training.wrist_data import WristDataset
from lerobot.policies.common.vla_utils import make_att_2d_masks


def smi():
    return subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.used,utilization.gpu,power.draw',
                                    '--format=csv'], text=True)


def measure(fn, warmup, rounds):
    for _ in range(warmup):
        fn()
    values = []
    for _ in range(rounds):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        values.append((time.perf_counter() - start) * 1000)
    return {'n': rounds, 'median_ms': float(np.median(values)), 'p95_ms': float(np.percentile(values, 95)),
            'samples_ms': values}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher', required=True)
    p.add_argument('--student', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--rounds', type=int, default=30)
    a = p.parse_args()
    if min(a.warmup, a.rounds) < 1:
        p.error('Positive warmup/round counts required')
    out = Path(a.output)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(123)
    teacher_cfg = MaskSmolVLAConfig.from_pretrained(a.teacher)
    student_cfg = VisionMaskFlowConfig.from_pretrained(a.student)
    teacher_cfg.device = student_cfg.device = 'cuda:0'
    teacher = MaskSmolVLAPolicy.from_pretrained(a.teacher, config=teacher_cfg).eval()
    student = VisionMaskFlowPolicy.from_pretrained(a.student, config=student_cfg).eval()
    ds = WristDataset(json.loads(Path(a.manifest).read_text()), 'val', 50)
    raw = default_collate([ds[0]])
    ds.close()
    stats = torch.load(Path(a.teacher) / 'normalization_stats.pt', weights_only=True, map_location='cpu')
    teacher_pre, _ = make_mask_smolvla_pre_post_processors(teacher_cfg, stats)
    student_pre, _ = make_vision_mask_flow_pre_post_processors(student_cfg, stats)
    tb, sb = teacher_pre(raw), student_pre(raw)
    sb.pop('task', None)
    result = {'device': torch.cuda.get_device_name(), 'dtype': 'bf16 autocast, fp32 weights',
              'python': platform.python_version(), 'torch': torch.__version__,
              'batch': 1, 'rgb_raw': [256, 256], 'rgb_processed': [512, 512],
              'chunk': 50, 'executed_steps': 5, 'integration_steps': 10,
              'warmup': a.warmup, 'rounds': a.rounds, 'gpu_before': smi(),
              'boundary': 'predict_action_chunk includes RGB/mask geometry; excludes tokenizer/normalization/H2D/data IO',
              'parameters': {name: {k: sum(p.numel() for p in v.parameters()) for k, v in policy.model.named_children()}
                             for name, policy in [('teacher', teacher), ('student', student)]}}
    result['total_parameters'] = {name: sum(p.numel() for p in policy.parameters())
                                 for name, policy in [('teacher', teacher), ('student', student)]}
    result['trainable_parameters'] = {name: sum(p.numel() for p in policy.parameters() if p.requires_grad)
                                     for name, policy in [('teacher', teacher), ('student', student)]}
    noise = torch.randn(1, 50, 32, device='cuda')
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        image, mask, state = student.prepare_observation(sb)
        teacher_image, _ = teacher.prepare_images(tb)
        visual = student.model.embed_image(image)
        teacher_visual = teacher.model.vlm_with_expert.embed_image(teacher_image[0][0])
        torch.testing.assert_close(visual, teacher_visual, rtol=0, atol=0)
        torch.testing.assert_close(student.model.mask_fusion(visual, mask, (8, 8)),
                                   teacher.model.mask_fusion(teacher_visual, mask, (8, 8)), rtol=0, atol=0)
        assert visual.shape == (1, 64, 960)
        result['frontend_equal'] = True
        fused = student.model.mask_fusion(visual, mask, (8, 8)) * 960 ** .5
        state_projected = student.model.state_proj(state)
        ti, tim = teacher.prepare_images(tb)
        prefix, valid, att = teacher.model.embed_prefix(ti, tim, tb['observation.language.tokens'],
                                    tb['observation.language.attention_mask'], teacher.prepare_state(tb))
        visible = make_att_2d_masks(valid, att)
        positions = valid.long().cumsum(1) - 1
        stages = {
            'teacher_visual_connector': lambda: teacher.model.vlm_with_expert.embed_image(image),
            'student_visual_connector': lambda: student.model.embed_image(image),
            'teacher_mask': lambda: teacher.model.mask_fusion(visual, mask, (8, 8)),
            'student_mask': lambda: student.model.mask_fusion(visual, mask, (8, 8)),
            'teacher_condition_kv': lambda: teacher.model.vlm_with_expert(attention_mask=visible,
                position_ids=positions, inputs_embeds=[prefix, None], use_cache=True),
            'student_condition_kv': lambda: student.model.build_cache(
                *student.model.condition_encoder(fused, state_projected, (8, 8))),
        }
        result['stages'] = {name: measure(fn, a.warmup, a.rounds) for name, fn in stages.items()}
        # Alternate end-to-end order to reduce monotonic thermal/load bias.
        for policy, batch in [(teacher, tb), (student, sb)]:
            for _ in range(a.warmup):
                policy.predict_action_chunk(batch, noise=noise)
        times = {'teacher': [], 'student': []}
        for i in range(a.rounds):
            pairs = [('teacher', teacher, tb), ('student', student, sb)]
            for name, policy, batch in pairs[::1 if i % 2 == 0 else -1]:
                torch.cuda.synchronize()
                start = time.perf_counter()
                actions = policy.predict_action_chunk(batch, noise=noise)
                torch.cuda.synchronize()
                times[name].append((time.perf_counter() - start) * 1000)
                assert actions.shape == (1, 50, 7) and torch.isfinite(actions).all()
        result['predict_action_chunk'] = {k: {'n': len(v), 'median_ms': float(np.median(v)),
            'p95_ms': float(np.percentile(v, 95)), 'samples_ms': v} for k, v in times.items()}
        before = student.model.cache_build_count
        cached = student.predict_action_chunk(sb, noise=noise)
        assert student.model.cache_build_count == before + 1
        uncached = student.predict_action_chunk(sb, noise=noise, use_cache=False)
        torch.testing.assert_close(cached, uncached, rtol=0, atol=0)
        result['cuda_bf16_cache_equal'] = True
        # Fresh observation call must rebuild once; mask perturbation only checks sensitivity.
        changed = dict(sb)
        changed['observation.target_mask'] = 1 - sb['observation.target_mask']
        other = student.predict_action_chunk(changed, noise=noise)
        result['mask_action_max_abs_difference'] = (cached - other).abs().max().item()
    result['train_step'] = {}
    for name, policy, batch in [('teacher', teacher, tb), ('student', student, sb)]:
        policy.train()
        optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=1e-4)
        def step():
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss, _ = policy(batch, noise=noise, time=torch.full((1,), .5, device='cuda'))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10., error_if_nonfinite=True)
            optimizer.step()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        result['train_step'][name] = measure(step, a.warmup, a.rounds)
        result['train_step'][name]['peak_allocated_gib'] = torch.cuda.max_memory_allocated() / 2**30
        result['train_step'][name]['incremental_peak_gib'] = (torch.cuda.max_memory_allocated() - baseline) / 2**30
        # Both models resident for fair alternating inference; report this memory caveat.
        optimizer.zero_grad(set_to_none=True)
        del optimizer
    result['memory_note'] = 'Both models resident; incremental peaks include optimizer state and activations. No training checkpoint saved.'
    result['gpu_after'] = smi()
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k in ('total_parameters', 'trainable_parameters',
                       'frontend_equal', 'cuda_bf16_cache_equal', 'mask_action_max_abs_difference')}, indent=2))
    print(f'Saved {out}')


if __name__ == '__main__':
    main()
