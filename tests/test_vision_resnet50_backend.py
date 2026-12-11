"""Spatial ResNet-50 backend and strict architecture-isolation tests."""
import json
import os

import pytest
import torch
from lerobot.configs import FeatureType, PolicyFeature
from vision_arm.vision_mask_flow.configuration import VisionMaskFlowConfig
from vision_arm.vision_mask_flow.modeling import VisionMaskFlowPolicy, ResNetSpatialEncoder
from vision_arm.vision_mask_flow.conversion import migrate_state, COPY_PREFIXES


def resnet_config(**overrides):
    values = dict(device='cpu', push_to_hub=False, vision_config={}, expert_config={
        'hidden_size': 32, 'intermediate_size': 64, 'num_hidden_layers': 2,
        'num_attention_heads': 4, 'num_key_value_heads': 2, 'head_dim': 8,
        'rms_norm_eps': 1e-5, 'attention_bias': False, 'mlp_bias': False},
        vision_backend='resnet50', connector_hidden_size=960, scale_factor=2,
        condition_hidden_size=24, condition_num_layers=2, condition_num_heads=4,
        condition_intermediate_size=48, resize_imgs_with_padding=(512, 512),
        max_state_dim=16, max_action_dim=8, chunk_size=3, n_action_steps=2, num_steps=2,
        input_features={'observation.images.wrist': PolicyFeature(FeatureType.VISUAL, (3, 16, 16)),
                        'observation.state': PolicyFeature(FeatureType.STATE, (9,))},
        output_features={'action': PolicyFeature(FeatureType.ACTION, (7,))})
    values.update(overrides)
    return VisionMaskFlowConfig(**values)


def resnet_batch():
    torch.manual_seed(91)
    image = torch.rand(1, 3, 16, 16)
    mask = torch.zeros(1, 1, 16, 16)
    mask[..., :8, :8] = 1
    return {'observation.images.wrist': image, 'observation.target_mask': mask,
            'observation.target_mask_valid': torch.ones(1, dtype=torch.bool),
            'observation.state': torch.randn(1, 9), 'action': torch.randn(1, 3, 7),
            'action_is_pad': torch.zeros(1, 3, dtype=torch.bool)}


@pytest.mark.parametrize("grid", [8, 16])
def test_layer3_spatial_shape_row_major_and_projection(grid):
    torch.set_num_threads(1)
    encoder = ResNetSpatialEncoder(pretrained=False, freeze=True, grid_size=grid)
    captured = {}
    def record_shape(_module, _inputs, output):
        captured['shape'] = tuple(output.shape)
    handle = encoder.backbone.layer3.register_forward_hook(record_shape)
    visual = encoder(torch.randn(1, 3, 512, 512))
    handle.remove()
    assert captured['shape'] == (1, 1024, 32, 32)
    assert visual.shape == (1, grid * grid, 960)
    assert isinstance(encoder.backbone.layer4, torch.nn.Identity)
    assert isinstance(encoder.backbone.avgpool, torch.nn.Identity)
    assert isinstance(encoder.backbone.fc, torch.nn.Identity)
    # Distinct cell values establish row-major (y, then x) flattening.
    cells = torch.arange(grid * grid, dtype=torch.float32).view(1, 1, grid, grid)
    feature_map = cells.repeat(1, 1024, 1, 1).repeat_interleave(32 // grid, -2).repeat_interleave(32 // grid, -1)
    tokens = encoder.pool_to_tokens(feature_map)
    assert tokens.shape == (1, grid * grid, 1024)
    torch.testing.assert_close(tokens[0, :, 0], torch.arange(grid * grid, dtype=torch.float32))


@pytest.mark.parametrize("grid", [8, 16])
def test_mask_and_rgb_share_padded_grid_and_change_condition_and_action(grid):
    torch.set_num_threads(1)
    policy = VisionMaskFlowPolicy(resnet_config(vision_grid_size=grid)).eval()
    batch = resnet_batch()
    image, target, state = policy.prepare_observation(batch)
    assert image.shape == (1, 3, 512, 512) and target.shape == (1, 1, 512, 512)
    # The upper-left source occupancy remains in the upper-left pooled cells.
    grid_mask = torch.nn.functional.adaptive_avg_pool2d(target, (grid, grid))
    assert grid_mask[0, 0, 0, 0] > 0 and grid_mask[0, 0, -1, -1] == 0
    cond_a, _ = policy.model.encode_condition(image, target, state)
    changed = dict(batch)
    changed['observation.target_mask'] = batch['observation.target_mask'].flip(-1)
    image_b, target_b, state_b = policy.prepare_observation(changed)
    cond_b, _ = policy.model.encode_condition(image_b, target_b, state_b)
    assert not torch.equal(cond_a, cond_b)
    noise = torch.randn(1, 3, 8)
    action_a = policy.model.sample_actions(image, target, state, noise=noise)
    action_b = policy.model.sample_actions(image_b, target_b, state_b, noise=noise)
    assert not torch.equal(action_a, action_b)
    cached = policy.model.sample_actions(image, target, state, noise=noise, use_cache=True)
    uncached = policy.model.sample_actions(image, target, state, noise=noise, use_cache=False)
    torch.testing.assert_close(cached, uncached, rtol=0, atol=0)


def test_rgb_mask_left_top_padding_uses_same_geometry():
    policy = VisionMaskFlowPolicy(resnet_config()).eval()
    image = torch.zeros(1, 3, 8, 16)
    image[:, :, :4, :6] = 1
    mask = torch.zeros(1, 1, 8, 16)
    mask[:, :, :4, :6] = 1
    batch = {'observation.images.wrist': image, 'observation.target_mask': mask,
             'observation.target_mask_valid': torch.ones(1, dtype=torch.bool),
             'observation.state': torch.zeros(1, 9)}
    resized_rgb, resized_mask, _ = policy.prepare_observation(batch)
    assert torch.all(resized_rgb[..., :256, :] == -1)
    assert torch.all(resized_mask[..., :256, :] == 0)
    assert resized_rgb[0, :, 300, 100].mean() > 0
    assert resized_mask[0, 0, 300, 100] > 0
    assert resized_rgb[0, :, 500, 500].mean() < 0
    assert resized_mask[0, 0, 500, 500] == 0

@pytest.mark.parametrize("grid", [8, 16])
def test_freezing_and_trainable_downstream_gradients(grid):
    torch.set_num_threads(1)
    policy = VisionMaskFlowPolicy(resnet_config(resnet_freeze=True, vision_grid_size=grid))
    policy.train()
    encoder = policy.model.resnet_encoder
    assert not encoder.backbone.training
    assert all(not p.requires_grad for p in encoder.backbone.parameters())
    batch = resnet_batch()
    loss, _ = policy(batch, noise=torch.randn(1, 3, 8), time=torch.full((1,), .5))
    loss.backward()
    for name in ('resnet_encoder.projection', 'mask_fusion', 'condition_encoder',
                 'prefix_adapters.0', 'action_expert'):
        params = [p for p in policy.model.get_submodule(name).parameters() if p.requires_grad]
        grads = [p.grad for p in params]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads), name
        assert sum(float(g.abs().sum()) for g in grads) > 0, name
    assert all(p.grad is None for p in encoder.backbone.parameters())


def test_resnet_normalization_modes():
    torch.set_num_threads(1)
    sample = torch.zeros(1, 3, 512, 512)
    captured = {}
    for mode in ('minus_one_one', 'imagenet'):
        encoder = ResNetSpatialEncoder(pretrained=False, freeze=True, normalization=mode).eval()
        def record(_module, inputs):
            captured[mode] = inputs[0].detach().clone()
        handle = encoder.backbone.conv1.register_forward_pre_hook(record)
        encoder(sample)
        handle.remove()
    torch.testing.assert_close(captured['minus_one_one'], sample)
    mean = torch.tensor((.485, .456, .406))[None, :, None, None]
    std = torch.tensor((.229, .224, .225))[None, :, None, None]
    torch.testing.assert_close(captured['imagenet'], ((.5 - mean) / std).expand_as(sample))

def test_unfrozen_backbone_and_cpu_bf16_forward():
    torch.set_num_threads(1)
    encoder = ResNetSpatialEncoder(pretrained=False, freeze=False)
    encoder.train()
    assert encoder.backbone.training
    visual = encoder(torch.randn(1, 3, 512, 512))
    visual.square().mean().backward()
    grad = encoder.backbone.layer3[0].conv1.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    frozen = ResNetSpatialEncoder(pretrained=False, freeze=True).eval()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        result = frozen(torch.randn(1, 3, 512, 512))
    assert result.shape == (1, 64, 960) and torch.isfinite(result).all()

def source_from_resnet_student(policy):
    source = {}
    for key, value in policy.state_dict().items():
        old = next((old + key[len(new):] for old, new in COPY_PREFIXES.items()
                    if key.startswith(new) and not old.startswith((
                        'model.vlm_with_expert.vlm.model.vision_model.',
                        'model.vlm_with_expert.vlm.model.connector.'))), None)
        if old is not None:
            source[old] = value.clone()
    source['model.vlm_with_expert.vlm.model.vision_model.legacy.weight'] = torch.ones(1)
    source['model.vlm_with_expert.vlm.model.connector.legacy.weight'] = torch.ones(1)
    source['model.vlm_with_expert.vlm.model.text_model.embed_tokens.weight'] = torch.ones(1)
    return source

@pytest.mark.parametrize("grid", [8, 16])
def test_conversion_drops_smol_tower_adds_resnet_and_strict_checkpoint(tmp_path, grid):
    torch.set_num_threads(1)
    cfg = resnet_config(vision_grid_size=grid)
    policy = VisionMaskFlowPolicy(cfg)
    source = source_from_resnet_student(policy)
    resumed = VisionMaskFlowPolicy(resnet_config(vision_grid_size=grid))
    report = migrate_state(resumed, source)
    assert report['backend'] == 'resnet50'
    assert {entry['source'].split('.model.')[-1].split('.')[0] for entry in report['dropped']} >= {
        'vision_model', 'connector'}
    assert any(x['target'].startswith('model.resnet_encoder.projection.') for x in report['new'])
    assert report['initialization']['backbone'].endswith('(random initialization)')
    assert report['target_parameters'] == sum(p.numel() for p in resumed.parameters())
    assert report['new_parameters'] == sum(p.numel() for name, p in resumed.named_parameters()
                                           if name.startswith('model.resnet_encoder.')
                                           or name.startswith('model.condition_encoder.')
                                           or name.startswith('model.prefix_adapters.'))
    checkpoint = tmp_path / 'resnet'
    policy.save_pretrained(checkpoint)
    restored = VisionMaskFlowPolicy.from_pretrained(checkpoint)
    assert restored.config.vision_backend == 'resnet50'
    batch = resnet_batch()
    noise = torch.randn(1, 3, 8)
    expected = policy.predict_action_chunk(batch, noise=noise)
    actual = restored.predict_action_chunk(batch, noise=noise)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    wrong = VisionMaskFlowConfig.from_pretrained(checkpoint)
    wrong.vision_backend = 'smolvlm'
    with pytest.raises(ValueError, match='vision_backend'):
        VisionMaskFlowPolicy.from_pretrained(checkpoint, config=wrong)

def test_invalid_resnet_and_smol_configurations():
    base = dict(vision_backend='resnet50', connector_hidden_size=960, resize_imgs_with_padding=(512, 512))
    for updates, match in [({'vision_backend': 'unknown'}, 'backend'),
                           ({'resnet_feature_stage': 'layer4'}, 'stage'),
                           ({'vision_grid_size': 4}, 'grid'),
                           ({'vision_input_normalization': 'bad'}, 'normalization'),
                           ({'connector_hidden_size': 768}, 'connector_hidden_size'),
                           ({'resize_imgs_with_padding': (256, 256)}, '512x512'),
                           ({'resnet_pretrained': True}, 'ImageNet normalization')]:
        values = dict(base, **updates)
        with pytest.raises(ValueError, match=match):
            resnet_config(**values)
    # Legacy SmolVLM construction remains the default and keeps its original path.
    assert VisionMaskFlowConfig.__dataclass_fields__['vision_backend'].default == 'smolvlm'

@pytest.mark.skipif(not torch.cuda.is_available() or os.environ.get('VISION_MASK_FLOW_TEST_CUDA') != '1',
                    reason='set VISION_MASK_FLOW_TEST_CUDA=1 on an available GPU')
def test_cuda_bf16_forward():
    torch.set_num_threads(1)
    encoder = ResNetSpatialEncoder(pretrained=False, freeze=True).cuda().eval()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        result = encoder(torch.randn(1, 3, 512, 512, device='cuda'))
    assert result.shape == (1, 64, 960) and torch.isfinite(result).all()


@pytest.mark.parametrize("grid", [8, 16])
def test_spatial16_mask_sampling_and_strict_grid_reload(tmp_path, grid):
    torch.set_num_threads(1)
    policy = VisionMaskFlowPolicy(resnet_config(vision_grid_size=grid)).eval()
    captured = {}
    def record(_module, inputs):
        captured['mask_input'] = tuple(inputs[0].shape)
    handle = policy.model.mask_fusion.mask_downscaling[0].register_forward_pre_hook(record)
    image, target, state = policy.prepare_observation(resnet_batch())
    condition, valid = policy.model.encode_condition(image, target, state)
    handle.remove()
    assert captured['mask_input'] == (1, 1, 4 * grid, 4 * grid)
    assert condition.shape == (1, grid * grid + 1, 24)
    assert valid.shape == (1, grid * grid + 1)
    cache = policy.model.build_cache(condition, valid)
    assert all(k.shape == v.shape == (1, grid * grid + 1, 2, 8) for k, v in cache.layers)
    checkpoint = tmp_path / 'policy'
    policy.save_pretrained(checkpoint)
    wrong = VisionMaskFlowConfig.from_pretrained(checkpoint)
    wrong.vision_grid_size = 24 - grid
    with pytest.raises(ValueError, match='vision_grid_size'):
        VisionMaskFlowPolicy.from_pretrained(checkpoint, config=wrong)
    encoder = policy.model.resnet_encoder
    with pytest.raises(ValueError, match='cannot upsample'):
        encoder.pool_to_tokens(torch.zeros(1, 1024, 4, 4))


def test_spatial16_uses_layer3_detail_absent_in_grid8():
    # Four layer3 cells per 8-grid dimension; two per 16-grid dimension.
    detail = torch.zeros(1, 1024, 32, 32)
    detail[..., :2, :2] = 1
    detail[..., :2, 2:4] = -1
    eight = ResNetSpatialEncoder(grid_size=8, pretrained=False)
    sixteen = ResNetSpatialEncoder(grid_size=16, pretrained=False)
    assert eight.pool_to_tokens(detail).abs().sum() == 0
    assert sixteen.pool_to_tokens(detail).abs().sum() > 0
