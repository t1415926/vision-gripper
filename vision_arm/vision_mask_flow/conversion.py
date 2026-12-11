"""Audited CPU teacher initialization, explicitly distinct from student resume."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

import torch
from safetensors import safe_open
from lerobot.configs import FeatureType, PolicyFeature
from .configuration import VisionMaskFlowConfig

PINNED_LEROBOT = '9f45b7b37cc4b33f8ecdb503aa4d209370bd528d'
COPY_PREFIXES = {
    'model.vlm_with_expert.vlm.model.vision_model.': 'model.vision_model.',
    'model.vlm_with_expert.vlm.model.connector.': 'model.connector.',
    'model.vlm_with_expert.lm_expert.': 'model.action_expert.',
    **{f'model.{name}.': f'model.{name}.' for name in (
        'mask_fusion', 'state_proj', 'action_in_proj', 'action_out_proj',
        'action_time_mlp_in', 'action_time_mlp_out')},
}
NEW_PREFIXES = ('model.condition_encoder.', 'model.prefix_adapters.')
RESNET_DROP_PREFIXES = (
    'model.vlm_with_expert.vlm.model.vision_model.',
    'model.vlm_with_expert.vlm.model.connector.',
)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def validate_discarded_language(source, text, layers):
    """Even discarded weights must match the declared teacher, without constructing it."""
    root = 'model.vlm_with_expert.vlm.'
    width, intermediate = text['hidden_size'], text['intermediate_size']
    q = text['num_attention_heads'] * text['head_dim']
    kv = text['num_key_value_heads'] * text['head_dim']
    expected = {root + 'lm_head.weight': (text['vocab_size'], width),
                root + 'model.text_model.embed_tokens.weight': (text['vocab_size'], width),
                root + 'model.text_model.norm.weight': (width,)}
    per_layer = {'input_layernorm.weight': (width,), 'post_attention_layernorm.weight': (width,),
                 'self_attn.q_proj.weight': (q, width), 'self_attn.k_proj.weight': (kv, width),
                 'self_attn.v_proj.weight': (kv, width), 'self_attn.o_proj.weight': (width, q),
                 'mlp.gate_proj.weight': (intermediate, width), 'mlp.up_proj.weight': (intermediate, width),
                 'mlp.down_proj.weight': (width, intermediate)}
    for layer in range(layers):
        expected.update({root + f'model.text_model.layers.{layer}.' + k: v for k, v in per_layer.items()})
    actual = {k for k in source.keys() if k.startswith(root + 'model.text_model.') or k.startswith(root + 'lm_head.')}
    if actual != set(expected):
        raise ValueError(f'Teacher language key coverage mismatch: missing={set(expected)-actual}, extra={actual-set(expected)}')
    for key, shape in expected.items():
        if tuple(source.get_slice(key).get_shape()) != shape:
            raise ValueError(f'Discarded teacher shape mismatch: {key}')


def migrate_state(policy, source):
    """Plan every source and target key BEFORE mutating; strict final load."""
    target = policy.state_dict()
    copied, dropped, mapped = [], [], {}
    layers = policy.config.expert_config['num_hidden_layers']
    copy_prefixes = COPY_PREFIXES
    drop_prefixes = ()
    if policy.config.vision_backend == 'resnet50':
        copy_prefixes = {old: new for old, new in COPY_PREFIXES.items()
                         if not old.startswith(RESNET_DROP_PREFIXES)}
        drop_prefixes = RESNET_DROP_PREFIXES
    new_prefixes = NEW_PREFIXES + (('model.resnet_encoder.',)
                                   if policy.config.vision_backend == 'resnet50' else ())
    drop_pattern = re.compile(
        r'model\.vlm_with_expert\.vlm\.(?:lm_head\.weight|model\.text_model\.(?:'
        r'embed_tokens\.weight|norm\.weight|layers\.(\d+)\.(?:'
        r'(?:input_layernorm|post_attention_layernorm)\.weight|'
        r'self_attn\.(?:q_proj|k_proj|v_proj|o_proj)\.weight|'
        r'mlp\.(?:gate_proj|up_proj|down_proj)\.weight)))')
    for key in source.keys():
        destination = next((new + key[len(old):] for old, new in copy_prefixes.items() if key.startswith(old)), None)
        value = source.get_tensor(key) if hasattr(source, 'get_tensor') else source[key]
        if destination is None:
            match = drop_pattern.fullmatch(key)
            is_resnet_drop = policy.config.vision_backend == 'resnet50' and key.startswith(drop_prefixes)
            if not is_resnet_drop and (not match or (match.group(1) is not None and int(match.group(1)) >= layers)):
                raise ValueError(f'Unlisted source key: {key}')
            dropped.append({'source': key, 'shape': list(value.shape), 'numel': value.numel()})
            continue
        if destination not in target or destination in mapped:
            raise ValueError(f'Unlisted or duplicate destination: {key} -> {destination}')
        if value.shape != target[destination].shape:
            raise ValueError(f'Shape mismatch: {key}: {tuple(value.shape)} != {tuple(target[destination].shape)}')
        mapped[destination] = value
        copied.append({'source': key, 'target': destination, 'shape': list(value.shape), 'numel': value.numel()})
    fresh = sorted(set(target) - set(mapped))
    parameters = dict(policy.named_parameters())
    unexpected = [key for key in fresh if not key.startswith(new_prefixes)]
    if unexpected:
        raise ValueError(f'Missing retained teacher keys: {unexpected}')
    target.update(mapped)
    policy.load_state_dict(target, strict=True)
    return {'backend': policy.config.vision_backend,
            'feature_stage': policy.config.resnet_feature_stage if policy.config.vision_backend == 'resnet50' else None,
            'grid_size': policy.config.vision_grid_size,
            'normalization': policy.config.vision_input_normalization,
            'pretrained': policy.config.resnet_pretrained,
            'resnet_freeze': policy.config.resnet_freeze,
            'copied': copied, 'dropped': dropped,
            'new': [{'target': k, 'shape': list(target[k].shape), 'numel': target[k].numel(),
                     'is_parameter': k in parameters} for k in fresh],
            'source_keys': len(copied) + len(dropped), 'target_keys': len(copied) + len(fresh),
            'source_parameters': sum(x['numel'] for x in copied + dropped),
            'retained_parameters': sum(parameters[k].numel() for k in mapped if k in parameters),
            'new_parameters': sum(parameters[k].numel() for k in fresh if k in parameters),
            'new_state_numel': sum(target[k].numel() for k in fresh),
            'target_parameters': sum(p.numel() for p in parameters.values()),
            'trainable_parameters': sum(p.numel() for p in parameters.values() if p.requires_grad),
            'initialization': (policy.model.resnet_encoder.initialization_info
                              if policy.config.vision_backend == 'resnet50' else {})}


def from_teacher_checkpoint(path, *, vlm_config_path=None, device='cpu', vision_backend='smolvlm',
                            resnet_variant='resnet50', resnet_feature_stage='layer3', vision_grid_size=8,
                            resnet_pretrained=False, resnet_freeze=False,
                            vision_input_normalization=None, **condition_overrides):
    """Reads config/weights only; never constructs a teacher or tokenizer."""
    from transformers import AutoConfig
    from .modeling import VisionMaskFlowPolicy
    root = Path(path).resolve()
    for file in ('COMPLETE', 'config.json', 'model.safetensors', 'normalization_stats.pt'):
        if not (root / file).is_file():
            raise ValueError(f'Incomplete teacher checkpoint: missing {file}')
    original = json.loads((root / 'config.json').read_text())
    if original.get('type') != 'mask_smolvla' or original.get('mask_fusion_type') != 'sam_dense':
        raise ValueError('Conversion requires an explicit sam_dense mask_smolvla teacher')
    if original.get('attention_mode') != 'cross_attn' or original.get('num_expert_layers', 0) > 0:
        raise ValueError('Only verified alternating equal-depth expert configuration is supported')
    if any(original.get(k) for k in ('adapt_to_pi_aloha', 'use_delta_joint_actions_aloha', 'add_image_special_tokens', 'empty_cameras')) or original.get('prefix_length', 0) > 0:
        raise ValueError('Unsupported teacher preprocessing or prefix convention')
    if original.get('n_obs_steps') != 1 or not original.get('require_valid_mask') or not original.get('allow_empty_valid_mask'):
        raise ValueError('Unsupported teacher observation/mask contract')
    if vlm_config_path:
        vlm = json.loads(Path(vlm_config_path).read_text())
    else:
        # CPU conversion ONLY: cached metadata, never network or model construction.
        vlm = AutoConfig.from_pretrained(original['vlm_model_name'], local_files_only=True).to_dict()
    text = vlm['text_config']
    if text.get('model_type') != 'llama' or text.get('attention_bias') or text.get('mlp_bias'):
        raise ValueError('Unsupported teacher expert family/bias convention')
    width = int(text['hidden_size'] * original['expert_width_multiplier'])
    intermediate = 256 * ((int(4 * int(2 * width / 3)) + 255) // 256)
    expert = {k: text[k] for k in ('num_attention_heads', 'num_key_value_heads', 'head_dim',
                                  'rms_norm_eps', 'hidden_act', 'attention_bias', 'mlp_bias')}
    expert.update(hidden_size=width, intermediate_size=intermediate,
                  num_hidden_layers=original['num_vlm_layers'], attention_dropout=0.)
    allowed = {'condition_hidden_size', 'condition_num_layers', 'condition_num_heads', 'condition_intermediate_size'}
    if set(condition_overrides) - allowed:
        raise ValueError(f'Unlisted student override: {set(condition_overrides) - allowed}')
    fields = {k: original[k] for k in ('mask_camera', 'target_mask_key', 'target_mask_valid_key',
              'mask_in_chans', 'max_state_dim', 'max_action_dim', 'chunk_size', 'n_action_steps',
              'num_steps', 'min_period', 'max_period', 'self_attn_every_n_layers')}
    fields['resize_imgs_with_padding'] = tuple(original['resize_imgs_with_padding'])
    if vision_input_normalization is None:
        vision_input_normalization = 'imagenet' if resnet_pretrained else 'minus_one_one'
    config_vision = vlm['vision_config']
    connector_size = text['hidden_size']
    vision_fields = dict(vision_backend=vision_backend, resnet_variant=resnet_variant,
                         resnet_feature_stage=resnet_feature_stage, vision_grid_size=vision_grid_size,
                         resnet_pretrained=resnet_pretrained, resnet_freeze=resnet_freeze,
                         vision_input_normalization=vision_input_normalization)
    if vision_backend == 'resnet50':
        config_vision = {}
        connector_size = 960
    elif vision_backend != 'smolvlm':
        raise ValueError(f'Unsupported vision backend: {vision_backend}')
    for key in ('input_features', 'output_features'):
        fields[key] = {name: PolicyFeature(FeatureType(value['type']), tuple(value['shape']))
                       for name, value in original[key].items()}
    cfg = VisionMaskFlowConfig(device='cpu', push_to_hub=False, vision_config=config_vision,
            expert_config=expert, connector_hidden_size=connector_size,
            scale_factor=vlm['scale_factor'], **fields, **vision_fields, **condition_overrides)
    # Validate normalization instead of silently changing it.
    if original['normalization_mapping'] != {k: v.value for k, v in cfg.normalization_mapping.items()}:
        raise ValueError('Unsupported teacher normalization')
    policy = VisionMaskFlowPolicy(cfg)
    with safe_open(root / 'model.safetensors', framework='pt', device='cpu') as source:
        validate_discarded_language(source, text, cfg.expert_config['num_hidden_layers'])
        report = migrate_state(policy, source)
    code_root = Path(__file__).resolve().parents[2]
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=code_root, text=True).strip()
    source_files = sorted(Path(__file__).parent.glob('*.py')) + [code_root / 'vision_arm/training/wrist_trainer.py']
    cfg.provenance = {'teacher_path': str(root), 'teacher_config_sha256': sha256(root / 'config.json'),
                      'teacher_weights_sha256': sha256(root / 'model.safetensors'),
                      'teacher_vlm_config_sha256': hashlib.sha256(json.dumps(vlm, sort_keys=True).encode()).hexdigest(),
                      'code_commit': commit, 'lerobot_commit': PINNED_LEROBOT,
                      'code_files_sha256': {str(p.relative_to(code_root)): sha256(p) for p in source_files},
                      'vision_initialization': {'backend': cfg.vision_backend,
                          'feature_stage': cfg.resnet_feature_stage if cfg.vision_backend == 'resnet50' else None,
                          'grid_size': cfg.vision_grid_size,
                          'normalization': cfg.vision_input_normalization,
                          'pretrained': cfg.resnet_pretrained,
                          'freeze': cfg.resnet_freeze,
                          'modules': getattr(policy.model.resnet_encoder, 'initialization_info', {})
                                     if cfg.vision_backend == 'resnet50' else {}},
                      'migration': report}
    cfg.device = str(device)
    policy.migration_report = report
    return policy.to(device)


def convert_teacher_checkpoint(source, destination, **kwargs):
    from .processor import make_vision_mask_flow_pre_post_processors
    dest = Path(destination)
    if dest.exists():
        raise FileExistsError(f'Conversion output exists: {dest}')
    policy = from_teacher_checkpoint(source, **kwargs)
    stats = torch.load(Path(source) / 'normalization_stats.pt', weights_only=True, map_location='cpu')
    pre, post = make_vision_mask_flow_pre_post_processors(policy.config, stats)
    dest.mkdir(parents=True)
    policy.save_pretrained(dest)
    pre.save_pretrained(dest)
    post.save_pretrained(dest)
    torch.save(stats, dest / 'normalization_stats.pt')
    (dest / 'migration_report.json').write_text(json.dumps(policy.config.provenance, indent=2) + '\n')
    initialization = ('ResNet-50 new initialization experiment' if policy.config.vision_backend == 'resnet50'
                      else 'SmolVLM teacher initialization')
    (dest / 'INITIALIZED').write_text(
        f'{initialization}; no student optimizer or training state. Not a resume checkpoint.\n')
    return policy
