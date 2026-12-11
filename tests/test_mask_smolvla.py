"""Offline tests with a tiny real SmolVLM and the upstream action expert."""
import copy
from types import SimpleNamespace

import pytest
import torch

from vision_arm.smolvla.spatial_mask import LayerNorm2d, SamStyleMaskFusion, SpatialMaskFusion, prepare_mask


def test_resize_top_left_and_validity():
    image = torch.zeros(1, 3, 2, 4)
    mask = torch.ones(1, 1, 2, 4)
    valid = torch.tensor([True])
    result = prepare_mask(mask, valid, image, (4, 4))
    assert not result[:, :, :2].any()
    assert result[:, :, 2:].all()
    with pytest.raises(ValueError, match='empty'):
        prepare_mask(mask * 0, valid, image, (4, 4))
    with pytest.raises(ValueError, match='unavailable'):
        prepare_mask(mask, ~valid, image, (4, 4))
    assert not prepare_mask(mask, ~valid, image, (4, 4), require_valid=False).any()
    with pytest.raises(ValueError, match='aligned'):
        prepare_mask(mask[:, :, :, :2], valid, image, (4, 4))
    with pytest.raises(ValueError, match='finite'):
        prepare_mask(mask * float('nan'), valid, image, (4, 4))


def test_fusion_spatial_order_and_zero_identity():
    fusion = SpatialMaskFusion(8)
    visual = torch.randn(2, 4, 8)
    mask = torch.zeros(2, 1, 8, 8)
    assert torch.equal(fusion(visual, mask, (2, 2)), visual)
    mask[0, :, :4, 4:] = 1
    mask[1, :, 4:, :4] = 1
    delta = fusion(visual, mask, (2, 2)) - visual
    assert torch.equal(delta.abs().sum(-1) > 0, torch.tensor([[0, 1, 0, 0], [0, 0, 1, 0]]).bool())
    delta.sum().backward()
    assert fusion.projection.weight.grad.abs().sum() > 0


def controlled_dense(hidden_size=8):
    fusion = SamStyleMaskFusion(hidden_size)
    # Route a single top-left subpixel through both downsamplers and the projection.
    # Leave both channel LayerNorms and GELUs intact, eliminating random coincidences.
    with torch.no_grad():
        for index in (0, 3, 6):
            conv = fusion.mask_downscaling[index]
            conv.weight.zero_()
            conv.bias.zero_()
            conv.weight[0, 0, 0, 0] = 1
    return fusion


def test_dense_layout_and_equal_occupancy_different_arrangement():
    fusion = controlled_dense()
    masks = torch.zeros(2, 1, 8, 8)
    masks[0, 0, 0, 4] = 1
    masks[1, 0, 4, 0] = 1
    delta = fusion(torch.zeros(2, 4, 8), masks, (2, 2))
    assert torch.equal(delta.abs().sum(-1) > 0,
                       torch.tensor([[False, True, False, False], [False, False, True, False]]))
    a = torch.zeros(1, 1, 4, 4)
    b = a.clone()
    a[0, 0, 0, 0] = 1
    b[0, 0, 0, 1] = 1
    visual = torch.zeros(1, 1, 8)
    linear = SpatialMaskFusion(8)
    assert torch.equal(linear(visual, a, (1, 1)), linear(visual, b, (1, 1)))
    assert not torch.equal(fusion(visual, a, (1, 1)), fusion(visual, b, (1, 1)))


@pytest.mark.parametrize('batch,grid,hidden', [(1, (1, 1), 7), (3, (2, 3), 32), (2, (8, 8), 960)])
def test_dense_shapes_mixed_empty_area_and_dtype(batch, grid, hidden):
    fusion = SamStyleMaskFusion(hidden)
    visual = torch.randn(batch, grid[0] * grid[1], hidden)
    mask = torch.zeros(batch, 1, 8 * grid[0], 8 * grid[1])
    assert torch.equal(fusion(visual, mask, grid), visual)
    mask[-1, 0, 0, 0] = 1
    seen = []
    handle = fusion.mask_downscaling[0].register_forward_pre_hook(lambda _, args: seen.append(args[0].clone()))
    result = fusion(visual, mask, grid)
    handle.remove()
    assert result.shape == visual.shape and torch.isfinite(result).all()
    assert torch.equal(result[:-1], visual[:-1])
    assert not torch.equal(result[-1], visual[-1])
    assert torch.equal(fusion(visual, mask.bool(), grid), result)
    assert seen[0].shape[-2:] == (4 * grid[0], 4 * grid[1])
    assert seen[0][-1, 0, 0, 0] == .25  # Area downsample retains a single-pixel target.
    with torch.autocast('cpu', dtype=torch.bfloat16):
        result = fusion(visual, mask, grid)
    assert result.dtype == visual.dtype and torch.isfinite(result).all()
    assert torch.equal(result[:-1], visual[:-1])
    fusion.to(dtype=torch.bfloat16)
    result = fusion(visual.bfloat16(), mask, grid)
    assert result.dtype == torch.bfloat16 and torch.isfinite(result).all()
    assert torch.equal(result[:-1], visual[:-1].bfloat16())


def test_dense_norm_and_validation():
    x = torch.randn(2, 4, 3, 5)
    norm = LayerNorm2d(4)
    expected = (x - x.mean(1, keepdim=True)) / (x.var(1, unbiased=False, keepdim=True) + 1e-6).sqrt()
    assert torch.allclose(norm(x), expected, atol=1e-6)
    for channels in (0, -4, 3, 5, 4.0, True):
        with pytest.raises(ValueError):
            SamStyleMaskFusion(8, channels)
    fusion = SamStyleMaskFusion(8)
    visual = torch.zeros(2, 4, 8)
    mask = torch.ones(2, 1, 8, 8)
    for bad in (mask * float('nan'), mask * float('inf'), mask * -1, mask * 2,
                mask[0], mask[:, :, :0], mask[:, :, :, :, None]):
        with pytest.raises(ValueError):
            fusion(visual, bad, (2, 2))
    for grid in ((0, 2), (2, 3), (2.0, 2)):
        with pytest.raises(ValueError):
            fusion(visual, mask, grid)
    with pytest.raises(ValueError):
        fusion(visual[:, :, :7], mask, (2, 2))


def test_config_validation():
    from vision_arm.smolvla.configuration_mask_smolvla import MaskSmolVLAConfig
    for kwargs in ({'mask_fusion_type': 'unknown'}, {'mask_in_chans': 3}, {'mask_in_chans': 0}):
        with pytest.raises(ValueError):
            MaskSmolVLAConfig(**kwargs)


@pytest.fixture(params=['occupancy_linear', 'sam_dense'])
def tiny(monkeypatch, request):
    from transformers import SmolVLMConfig
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.smolvla import smolvlm_with_expert as upstream
    from vision_arm.smolvla.configuration_mask_smolvla import MaskSmolVLAConfig
    from vision_arm.smolvla.modeling_mask_smolvla import MaskSmolVLAPolicy

    vlm = SmolVLMConfig(
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                           num_attention_heads=4, image_size=16, patch_size=4),
        text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                         vocab_size=32, max_position_embeddings=128),
        scale_factor=2, image_token_id=1,
    )
    monkeypatch.setattr(upstream.AutoConfig, 'from_pretrained', lambda *a, **k: copy.deepcopy(vlm))
    monkeypatch.setattr(upstream.AutoProcessor, 'from_pretrained', lambda *a, **k:
                        SimpleNamespace(tokenizer=SimpleNamespace(fake_image_token_id=1, global_image_token_id=2)))
    config = MaskSmolVLAConfig(
        mask_fusion_type=request.param,
        device='cpu', resize_imgs_with_padding=(16, 16), num_vlm_layers=2,
        chunk_size=3, n_action_steps=2, num_steps=2,
        max_state_dim=4, max_action_dim=4, expert_width_multiplier=1.0,
        input_features={'observation.images.agentview': PolicyFeature(FeatureType.VISUAL, (3, 8, 16)),
                        'observation.state': PolicyFeature(FeatureType.STATE, (4,))},
        output_features={'action': PolicyFeature(FeatureType.ACTION, (4,))},
    )
    torch.manual_seed(7)
    policy = MaskSmolVLAPolicy(config)
    batch = {
        'observation.images.agentview': torch.rand(2, 3, 8, 16),
        'observation.target_mask': torch.zeros(2, 1, 8, 16),
        'observation.target_mask_valid': torch.ones(2, dtype=torch.bool),
        'observation.state': torch.randn(2, 4),
        'observation.language.tokens': torch.tensor([[3, 4, 0], [5, 6, 7]]),
        'observation.language.attention_mask': torch.tensor([[True, True, False], [True, True, True]]),
        'action': torch.randn(2, 3, 4),
    }
    batch['observation.target_mask'][:, :, :, :8] = 1
    return policy, batch


def test_real_forward_backward_and_sampling(tiny):
    policy, batch = tiny
    policy.train()
    loss, _ = policy(batch, noise=torch.ones(2, 3, 4), time=torch.full((2,), .5))
    assert torch.isfinite(loss)
    loss.backward()
    gradients = [p.grad for name, p in policy.model.mask_fusion.named_parameters()
                 if 'weight' in name and p.ndim >= 2]
    assert gradients and all(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
                             for g in gradients)
    optimizer = torch.optim.AdamW(p for p in policy.parameters() if p.requires_grad)
    optimized = {id(p) for group in optimizer.param_groups for p in group['params']}
    assert all(id(p) in optimized for p in policy.model.mask_fusion.parameters())
    assert all(p.grad is None for p in policy.model.vlm_with_expert.vlm.parameters())
    assert any(p.grad is not None for p in policy.model.vlm_with_expert.lm_expert.parameters())
    policy.eval()
    noise = torch.ones(2, 3, 4)
    a = policy.predict_action_chunk(batch, noise=noise)
    assert a.shape == (2, 3, 4) and torch.isfinite(a).all()
    other = dict(batch)
    other['observation.target_mask'] = 1 - batch['observation.target_mask']
    b = policy.predict_action_chunk(other, noise=noise)
    assert not torch.equal(a, b)  # structural sensitivity, NOT trained target accuracy
    assert torch.equal(a, policy.predict_action_chunk(batch, noise=noise))


def test_prefix_matches_upstream_with_zero_mask(tiny):
    from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching
    policy, batch = tiny
    policy.config.require_valid_mask = False
    batch['observation.target_mask_valid'][:] = False
    images, valid = policy.prepare_images(batch)
    args = (valid, batch['observation.language.tokens'], batch['observation.language.attention_mask'])
    expected = VLAFlowMatching.embed_prefix(policy.model, [images[0][0]], *args, state=batch['observation.state'])
    actual = policy.model.embed_prefix(images, *args, state=batch['observation.state'])
    assert all(torch.equal(a, b) for a, b in zip(expected, actual))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not selected/available')
def test_cuda_bf16_real_backward(tiny):
    if not torch.cuda.is_bf16_supported():
        pytest.skip('Selected GPU does not support BF16')
    policy, batch = tiny
    policy.to('cuda').train()
    policy.config.device = 'cuda'
    batch = {k: v.to('cuda') for k, v in batch.items()}
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss, _ = policy(batch, noise=torch.ones(2, 3, 4, device='cuda'),
                         time=torch.full((2,), .5, device='cuda'))
    assert torch.isfinite(loss)
    loss.backward()
    for name, parameter in policy.model.mask_fusion.named_parameters():
        if 'weight' in name and parameter.ndim >= 2:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            assert parameter.grad.abs().sum() > 0
    assert all(p.grad is None for p in policy.model.vlm_with_expert.vlm.parameters())


def test_missing_mask_clears_action_queue(tiny):
    policy, batch = tiny
    policy.select_action(batch)
    assert len(policy._queues['action']) == 1
    batch['observation.target_mask_valid'][:] = False
    with pytest.raises(ValueError, match='unavailable'):
        policy.select_action(batch)
    assert len(policy._queues['action']) == 0


def test_checkpoint_roundtrip_and_base_loading(tiny, tmp_path):
    from safetensors.torch import save_file
    from vision_arm.smolvla.modeling_mask_smolvla import MaskSmolVLAPolicy
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    import dataclasses
    policy, batch = tiny
    policy.save_pretrained(tmp_path / 'mask')
    restored = MaskSmolVLAPolicy.from_pretrained(tmp_path / 'mask')
    assert restored.config.mask_camera == policy.config.mask_camera
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in policy.state_dict().items())
    assert restored.config.mask_fusion_type == policy.config.mask_fusion_type
    if policy.config.mask_fusion_type == 'occupancy_linear':
        import json
        config_file = tmp_path / 'mask' / 'config.json'
        legacy = json.loads(config_file.read_text())
        legacy.pop('mask_fusion_type')
        legacy.pop('mask_in_chans')
        config_file.write_text(json.dumps(legacy))
        legacy_policy = MaskSmolVLAPolicy.from_pretrained(tmp_path / 'mask')
        assert legacy_policy.config.mask_fusion_type == 'occupancy_linear'
        assert all(torch.equal(v, legacy_policy.state_dict()[k]) for k, v in policy.state_dict().items())
        noise = torch.ones(2, 3, 4)
        assert torch.equal(policy.predict_action_chunk(batch, noise=noise),
                           legacy_policy.predict_action_chunk(batch, noise=noise))
    wrong = copy.deepcopy(policy.config)
    wrong.mask_fusion_type = 'sam_dense' if wrong.mask_fusion_type == 'occupancy_linear' else 'occupancy_linear'
    with pytest.raises(RuntimeError):
        MaskSmolVLAPolicy.from_pretrained(tmp_path / 'mask', config=wrong)
    with pytest.raises(ValueError, match='warm-start'):
        MaskSmolVLAPolicy.from_base_pretrained(tmp_path / 'mask', mask_camera=policy.config.mask_camera)
    base_dir = tmp_path / 'base'
    base_dir.mkdir()
    values = {f.name: getattr(policy.config, f.name) for f in dataclasses.fields(SmolVLAConfig) if f.init}
    values['input_features'] = {k: v for k, v in values['input_features'].items() if 'target_mask' not in k}
    SmolVLAConfig(**values).save_pretrained(base_dir)
    state = {k: v.contiguous() for k, v in policy.state_dict().items() if 'mask_fusion' not in k}
    save_file(state, base_dir / 'model.safetensors')
    restored = MaskSmolVLAPolicy.from_base_pretrained(base_dir, mask_camera=policy.config.mask_camera,
                                                    mask_fusion_type=policy.config.mask_fusion_type)
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in state.items())
    state['unexpected.weight'] = torch.ones(1)
    save_file(state, base_dir / 'model.safetensors')
    with pytest.raises(ValueError, match='mismatch'):
        MaskSmolVLAPolicy.from_base_pretrained(base_dir, mask_camera=policy.config.mask_camera,
                                             mask_fusion_type=policy.config.mask_fusion_type)
    state.pop('unexpected.weight')
    state.pop('model.state_proj.bias')
    save_file(state, base_dir / 'model.safetensors')
    with pytest.raises(ValueError, match='mismatch'):
        MaskSmolVLAPolicy.from_base_pretrained(base_dir, mask_camera=policy.config.mask_camera,
                                             mask_fusion_type=policy.config.mask_fusion_type)


def test_mask_batch_processor():
    from vision_arm.smolvla.processor_mask_smolvla import MaskBatchStep
    step = MaskBatchStep()
    obs = {'observation.target_mask': torch.ones(1, 8, 8),
           'observation.target_mask_valid': torch.tensor(True)}
    out = step.observation(obs)
    assert out[step.mask_key].shape == (1, 1, 8, 8)
    assert out[step.valid_key].shape == (1,)
    assert out[step.valid_key].dtype == torch.bool
    assert step.observation(out)[step.mask_key].shape == (1, 1, 8, 8)


def test_connector_pixel_shuffle_alignment():
    from transformers import SmolVLMConfig
    from transformers.models.smolvlm.modeling_smolvlm import SmolVLMConnector
    connector = SmolVLMConnector(SmolVLMConfig())
    locations = torch.arange(16.).reshape(1, 16, 1)
    shuffled = connector.pixel_shuffle(locations, 2)
    expected = torch.tensor([[[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]]]).float()
    # Intra-cell channel order is irrelevant to occupancy; cell order is essential.
    assert torch.equal(shuffled.sort(-1).values, expected)


def test_full_processor_preserves_masks_and_normalizes_state(tiny, monkeypatch):
    from transformers import PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from lerobot.processor import tokenizer_processor
    from vision_arm.smolvla.processor_mask_smolvla import make_mask_smolvla_pre_post_processors
    tokenizer = Tokenizer(WordLevel({'[UNK]': 0, '[PAD]': 1, 'pick': 2}, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='[UNK]', pad_token='[PAD]')
    monkeypatch.setattr(tokenizer_processor.AutoTokenizer, 'from_pretrained', lambda *a, **k: fast)
    policy, batch = tiny
    stats = {'observation.state': {'mean': torch.ones(4), 'std': torch.ones(4) * 2},
             'action': {'mean': torch.ones(4), 'std': torch.ones(4) * 2}}
    pre, post = make_mask_smolvla_pre_post_processors(policy.config, stats)
    sample = {key: value[0] for key, value in batch.items() if 'language' not in key and key != 'action'}
    sample['task'] = 'pick'
    processed = pre(sample)
    assert torch.equal(processed['observation.target_mask'], batch['observation.target_mask'][:1])
    assert processed['observation.target_mask_valid'].dtype == torch.bool
    assert processed['observation.target_mask_valid'].shape == (1,)
    assert torch.allclose(processed['observation.state'], (batch['observation.state'][:1] - 1) / 2)
    assert policy.predict_action_chunk(processed).shape == (1, 3, 4)
    assert torch.equal(post(torch.zeros(1, 3, 4)), torch.ones(1, 3, 4))


def test_training_entrypoint_one_step(tiny, tmp_path, monkeypatch):
    import dataclasses
    import runpy
    import sys
    from pathlib import Path
    from safetensors.torch import save_file
    from transformers import PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from lerobot.processor import tokenizer_processor
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from vision_arm.smolvla.modeling_mask_smolvla import MaskSmolVLAPolicy
    policy, batch = tiny
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({'[UNK]': 0, '[PAD]': 1, 'pick': 2}, unk_token='[UNK]')),
        unk_token='[UNK]', pad_token='[PAD]')
    monkeypatch.setattr(tokenizer_processor.AutoTokenizer, 'from_pretrained', lambda *a, **k: tokenizer)
    base = tmp_path / 'base'
    base.mkdir()
    cfg = {f.name: getattr(policy.config, f.name) for f in dataclasses.fields(SmolVLAConfig) if f.init}
    cfg['input_features'] = {k: v for k, v in cfg['input_features'].items() if 'target_mask' not in k}
    SmolVLAConfig(**cfg).save_pretrained(base)
    save_file({k: v.contiguous() for k, v in policy.state_dict().items() if 'mask_fusion' not in k},
              base / 'model.safetensors')
    samples = tmp_path / 'samples'
    samples.mkdir()
    for i in range(2):
        sample = {k: v[i] for k, v in batch.items() if 'language' not in k}
        sample['task'] = 'pick'
        torch.save(sample, samples / f'{i}.pt')
    stats = tmp_path / 'stats.pt'
    torch.save({k: {'mean': torch.zeros(4), 'std': torch.ones(4)}
                for k in ('observation.state', 'action')}, stats)
    output = tmp_path / 'trained'
    monkeypatch.setattr(sys, 'argv', ['train_mask_smolvla.py', '--base-checkpoint', str(base),
                        '--samples', str(samples), '--stats', str(stats), '--output', str(output),
                        '--steps', '1', '--batch-size', '2', '--device', 'cpu',
                        '--mask-fusion-type', policy.config.mask_fusion_type, '--mask-in-chans', '16'])
    runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts/train_mask_smolvla.py'), run_name='__main__')
    loaded = MaskSmolVLAPolicy.from_pretrained(output)
    assert loaded.config.mask_fusion_type == policy.config.mask_fusion_type
    assert (output / 'policy_preprocessor.json').exists()
    assert (output / 'policy_postprocessor.json').exists()
    assert (output / 'normalization_stats.pt').exists()
    assert torch.isfinite(loaded.predict_action_chunk(batch)).all()
