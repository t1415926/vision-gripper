"""Offline real vision/connector/expert tests, with strict migration coverage."""
import copy
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from lerobot.configs import FeatureType, PolicyFeature
from vision_arm.vision_mask_flow.configuration import VisionMaskFlowConfig
from vision_arm.vision_mask_flow.modeling import VisionMaskFlowPolicy, ConditionCache
from vision_arm.vision_mask_flow.conditioning import spatial_sincos
from vision_arm.vision_mask_flow.conversion import migrate_state, COPY_PREFIXES


def tiny_config():
    return VisionMaskFlowConfig(device='cpu', push_to_hub=False,
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                           num_attention_heads=4, image_size=16, patch_size=4),
        expert_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                           rms_norm_eps=1e-5, attention_bias=False, mlp_bias=False),
        connector_hidden_size=32, scale_factor=2, condition_hidden_size=24,
        condition_num_layers=2, condition_num_heads=4, condition_intermediate_size=48,
        resize_imgs_with_padding=(16, 16), max_state_dim=16, max_action_dim=8,
        chunk_size=3, n_action_steps=2, num_steps=2,
        input_features={'observation.images.wrist': PolicyFeature(FeatureType.VISUAL, (3, 8, 16)),
                        'observation.state': PolicyFeature(FeatureType.STATE, (9,))},
        output_features={'action': PolicyFeature(FeatureType.ACTION, (7,))})


def tiny_batch():
    batch = {'observation.images.wrist': torch.rand(2, 3, 8, 16),
             'observation.target_mask': torch.zeros(2, 1, 8, 16),
             'observation.target_mask_valid': torch.ones(2, dtype=torch.bool),
             'observation.state': torch.randn(2, 9), 'action': torch.randn(2, 3, 7),
             'action_is_pad': torch.tensor([[False, False, True], [False, False, False]])}
    batch['observation.target_mask'][0, :, :, :8] = 1
    return batch


@pytest.fixture
def tiny():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    return VisionMaskFlowPolicy(tiny_config()), tiny_batch()


def test_no_text_offline_gradients_and_cache(tiny, tmp_path):
    from transformers import AutoTokenizer, AutoConfig, SmolVLMForConditionalGeneration
    policy, batch = tiny
    noise = torch.randn(2, 3, 8)
    with patch.object(AutoTokenizer, 'from_pretrained', side_effect=AssertionError('tokenizer forbidden')), \
         patch.object(AutoConfig, 'from_pretrained', side_effect=AssertionError('Hub config forbidden')), \
         patch.object(SmolVLMForConditionalGeneration, '__init__', side_effect=AssertionError('VLM forbidden')):
        policy.train()
        loss, _ = policy(batch, noise=noise, time=torch.full((2,), .5))
        loss.backward()
        for name in ('condition_encoder.visual_projection', 'condition_encoder.state_projection',
                     'condition_encoder.layers.0', 'prefix_adapters.0', 'prefix_adapters.1',
                     'mask_fusion', 'state_proj', 'action_expert'):
            grads = [p.grad for p in policy.model.get_submodule(name).parameters()]
            assert all(g is not None and torch.isfinite(g).all() for g in grads), name
            assert sum(g.abs().sum() for g in grads) > 0, name
        for module in (policy.model.vision_model, policy.model.connector):
            assert all(p.grad is None and not p.requires_grad for p in module.parameters())
        assert {id(p) for p in policy.get_optim_params()} == {id(p) for p in policy.parameters() if p.requires_grad}
        count = policy.model.cache_build_count
        cached = policy.predict_action_chunk(batch, noise=noise)
        assert policy.model.cache_build_count == count + 1
        uncached = policy.predict_action_chunk(batch, noise=noise, use_cache=False)
        torch.testing.assert_close(cached, uncached, rtol=0, atol=0)
        assert cached.shape == (2, 3, 7) and torch.isfinite(cached).all()
        extra = dict(batch, task=['ignored', 'also ignored'])
        torch.testing.assert_close(cached, policy.predict_action_chunk(extra, noise=noise), rtol=0, atol=0)
        policy.save_pretrained(tmp_path)
        restored = VisionMaskFlowPolicy.from_pretrained(tmp_path)
        torch.testing.assert_close(cached, restored.predict_action_chunk(batch, noise=noise), rtol=0, atol=0)
        assert not any(any(x in name for x in ('text_model', 'embed_tokens', 'lm_head', 'vlm_with_expert'))
                       for name, _ in restored.named_modules())
        assert not any(isinstance(m, torch.nn.Embedding) for m in restored.model.action_expert.modules())


def test_condition_visibility_positions_mask_sensitivity(tiny):
    policy, batch = tiny
    image, target, state = policy.prepare_observation(batch)
    a, valid = policy.model.encode_condition(image, target, state)
    b, _ = policy.model.encode_condition(image, target, state + 3)
    torch.testing.assert_close(a[:, :-1], b[:, :-1], rtol=0, atol=0)
    assert not torch.equal(a[:, -1], b[:, -1])
    pos = spatial_sincos(2, 3, 24, 'cpu', torch.float32)
    torch.testing.assert_close(pos[0, :12], pos[1, :12])
    torch.testing.assert_close(pos[0, 12:], pos[3, 12:])
    changed = dict(batch, **{'observation.target_mask': batch['observation.target_mask'].flip(-1)})
    noise = torch.randn(2, 3, 8)
    first = policy.predict_action_chunk(batch, noise=noise)
    second = policy.predict_action_chunk(changed, noise=noise)
    assert not torch.equal(first[0], second[0])
    torch.testing.assert_close(first[1], second[1], rtol=0, atol=0)
    visual = policy.model.embed_image(image)
    fused = policy.model.mask_fusion(visual, target, (2, 2))
    assert torch.equal(visual[1], fused[1])


@pytest.mark.parametrize('kind', ['invalid', 'misaligned', 'nan', 'range', 'rgb_nan', 'rgb_range', 'state_nan', 'camera_pad'])
def test_input_validation_resets_queue(tiny, kind):
    policy, batch = tiny
    policy.select_action(batch)
    assert len(policy._action_queue) == 1
    bad = {k: v.clone() for k, v in batch.items()}
    if kind == 'invalid':
        bad['observation.target_mask_valid'][0] = False
    elif kind == 'misaligned':
        bad['observation.target_mask'] = bad['observation.target_mask'][..., :4]
    elif kind in ('nan', 'range'):
        bad['observation.target_mask'][0, 0, 0, 0] = float('nan') if kind == 'nan' else 2
    elif kind in ('rgb_nan', 'rgb_range'):
        bad['observation.images.wrist'][0, 0, 0, 0] = float('nan') if kind == 'rgb_nan' else -1
    elif kind == 'state_nan':
        bad['observation.state'][0, 0] = float('nan')
    else:
        bad['observation.images.wrist_padding_mask'] = torch.tensor([False, True])
    with pytest.raises(ValueError):
        policy.select_action(bad)
    assert not policy._action_queue


def test_action_padding_queue_and_reset(tiny):
    policy, batch = tiny
    noise, time = torch.randn(2, 3, 8), torch.full((2,), .3)
    sample, _ = policy(batch, noise, time, reduction='none')
    mean, _ = policy(batch, noise, time)
    torch.testing.assert_close(mean, (sample * torch.tensor([2, 3])).sum() / 5)
    all_pad = dict(batch, action_is_pad=torch.ones(2, 3, dtype=torch.bool))
    assert policy(all_pad, noise, time)[0] == 0
    count = policy.model.cache_build_count
    chunk = policy.predict_action_chunk(batch, noise=noise)
    for i in range(2):
        torch.testing.assert_close(policy.select_action(batch, noise=noise), chunk[:, i])
    assert policy.model.cache_build_count == count + 2
    policy.reset()  # Required boundary for target identity switches.
    policy.select_action(batch, noise=noise)
    assert policy.model.cache_build_count == count + 3


def source_from_student(policy):
    state = {}
    for key, value in policy.state_dict().items():
        source = next((old + key[len(new):] for old, new in COPY_PREFIXES.items() if key.startswith(new)), None)
        if source is not None:
            state[source] = value.clone()
    state['model.vlm_with_expert.vlm.model.text_model.embed_tokens.weight'] = torch.randn(10, 32)
    return state


def test_strict_migration(tiny):
    policy, batch = tiny
    source = source_from_student(policy)
    student = VisionMaskFlowPolicy(tiny_config())
    report = migrate_state(student, source)
    assert report['source_keys'] == len(source)
    assert report['target_keys'] == len(student.state_dict())
    image, _, _ = policy.prepare_observation(batch)
    torch.testing.assert_close(policy.model.embed_image(image), student.model.embed_image(image), rtol=0, atol=0)
    bad = dict(source, mystery=torch.ones(1))
    with pytest.raises(ValueError, match='Unlisted'):
        migrate_state(student, bad)
    bad = dict(source)
    bad['model.state_proj.weight'] = torch.ones(2, 2)
    with pytest.raises(ValueError, match='Shape'):
        migrate_state(student, bad)
    del bad['model.state_proj.weight']
    with pytest.raises(ValueError, match='Missing retained'):
        migrate_state(student, bad)


def test_student_resume_rejects_teacher(tmp_path):
    (tmp_path / 'config.json').write_text(json.dumps({'type': 'mask_smolvla'}))
    with pytest.raises(ValueError, match='rejects teacher'):
        VisionMaskFlowPolicy.from_pretrained(tmp_path)


def test_discarded_language_shape_and_coverage():
    from vision_arm.vision_mask_flow.conversion import validate_discarded_language
    text = dict(hidden_size=32, intermediate_size=64, num_attention_heads=4,
                num_key_value_heads=2, head_dim=8, vocab_size=10)
    root = 'model.vlm_with_expert.vlm.'
    tensors = {root + 'lm_head.weight': (10, 32),
               root + 'model.text_model.embed_tokens.weight': (10, 32),
               root + 'model.text_model.norm.weight': (32,)}
    layer = {'input_layernorm.weight': (32,), 'post_attention_layernorm.weight': (32,),
             'self_attn.q_proj.weight': (32, 32), 'self_attn.k_proj.weight': (16, 32),
             'self_attn.v_proj.weight': (16, 32), 'self_attn.o_proj.weight': (32, 32),
             'mlp.gate_proj.weight': (64, 32), 'mlp.up_proj.weight': (64, 32),
             'mlp.down_proj.weight': (32, 64)}
    tensors.update({root + 'model.text_model.layers.0.' + k: v for k, v in layer.items()})
    class Reader:
        def keys(self):
            return tensors.keys()
        def get_slice(self, key):
            return SimpleNamespace(get_shape=lambda: tensors[key])
    validate_discarded_language(Reader(), text, 1)
    tensors[root + 'lm_head.weight'] = (1, 1)
    with pytest.raises(ValueError, match='shape mismatch'):
        validate_discarded_language(Reader(), text, 1)
    del tensors[root + 'lm_head.weight']
    with pytest.raises(ValueError, match='coverage mismatch'):
        validate_discarded_language(Reader(), text, 1)


def test_processor_without_text(tiny, tmp_path):
    from transformers import AutoTokenizer
    from vision_arm.vision_mask_flow.processor import make_vision_mask_flow_pre_post_processors
    policy, batch = tiny
    stats = {'observation.state': {'mean': torch.ones(9), 'std': torch.full((9,), 2.)},
             'action': {'mean': torch.ones(7), 'std': torch.full((7,), 2.)}}
    with patch.object(AutoTokenizer, 'from_pretrained', side_effect=AssertionError('tokenizer forbidden')):
        pre, post = make_vision_mask_flow_pre_post_processors(policy.config, stats)
        out = pre(batch)
        assert not any('language' in k for k in out)
        torch.testing.assert_close(out['observation.state'], (batch['observation.state'] - 1) / 2)
        torch.testing.assert_close(post(out['action']), batch['action'])
        torch.testing.assert_close(out['observation.target_mask'], batch['observation.target_mask'])
        pre.save_pretrained(tmp_path)
        post.save_pretrained(tmp_path)
        assert 'tokenizer' not in (tmp_path / 'policy_preprocessor.json').read_text().lower()


def test_expert_matches_pinned_upstream_cache_interface(tiny):
    from transformers import DynamicCache
    from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel
    policy, batch = tiny
    model = policy.model
    condition, valid = model.encode_condition(*policy.prepare_observation(batch))
    cache = model.build_cache(condition, valid)
    noise, time = torch.randn(2, 3, 8), torch.full((2,), .5)
    hidden = model.embed_suffix(noise, time)
    expected = model.action_expert(hidden, cache)
    # Exercise upstream forward with its real DynamicCache, without a teacher/VLM.
    upstream = SmolVLMWithExpertModel.__new__(SmolVLMWithExpertModel)
    torch.nn.Module.__init__(upstream)
    upstream.lm_expert = model.action_expert
    ec = SimpleNamespace(**policy.config.expert_config)
    upstream.num_vlm_layers = upstream.num_expert_layers = len(model.action_expert.layers)
    upstream.self_attn_every_n_layers = policy.config.self_attn_every_n_layers
    upstream.attention_mode = 'cross_attn'
    upstream.num_attention_heads = ec.num_attention_heads
    upstream.num_key_value_heads = ec.num_key_value_heads
    upstream.vlm = SimpleNamespace(config=SimpleNamespace(text_config=ec))
    upstream.get_vlm_model = lambda: SimpleNamespace(text_model=SimpleNamespace(
        layers=[None] * ec.num_hidden_layers, norm=None))
    dynamic = DynamicCache()
    for i, (k, v) in enumerate(cache.layers):
        dynamic.update(k.transpose(1, 2), v.transpose(1, 2), i)
    mask = torch.cat([valid[:, None].expand(-1, 3, -1),
                      torch.ones(3, 3, dtype=torch.bool).tril()[None].expand(2, -1, -1)], -1)
    positions = valid.sum(1)[:, None] + torch.arange(3)[None]
    (_, result), _ = upstream(attention_mask=mask, position_ids=positions, past_key_values=dynamic,
                             inputs_embeds=[None, hidden], use_cache=True)
    torch.testing.assert_close(result, expected, rtol=1e-6, atol=1e-6)
    dynamic.crop(valid.shape[1])
    assert all(layer.keys.shape[2] == valid.shape[1] for layer in dynamic.layers)


def test_condition_padding_and_cpu_bf16(tiny):
    policy, batch = tiny
    image, mask, state = policy.prepare_observation(batch)
    visual = policy.model.embed_image(image)
    projected_state = policy.model.state_proj(state)
    valid = torch.ones(2, 5, dtype=torch.bool)
    valid[:, 0] = False
    first, _ = policy.model.condition_encoder(visual, projected_state, (2, 2), valid)
    altered = visual.clone()
    altered[:, 0] += 100
    second, _ = policy.model.condition_encoder(altered, projected_state, (2, 2), valid)
    torch.testing.assert_close(first[:, 1:], second[:, 1:], rtol=0, atol=0)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        loss, _ = policy(batch)
        assert torch.isfinite(loss)
        loss.backward()


@pytest.mark.parametrize('changes', [{'condition_num_heads': 5}, {'condition_hidden_size': 23},
                                    {'condition_num_layers': 0}, {'num_steps': 0}])
def test_configuration_validation(changes):
    import dataclasses
    with pytest.raises(ValueError):
        dataclasses.replace(tiny_config(), **changes)
