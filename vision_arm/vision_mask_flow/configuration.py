"""Self-contained student configuration, without language or Hub dependencies."""
from dataclasses import dataclass, field
import json
from pathlib import Path

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
from lerobot.optim.optimizers import AdamWConfig


@PreTrainedConfig.register_subclass('vision_mask_flow')
@dataclass
class VisionMaskFlowConfig(PreTrainedConfig):
    vision_config: dict = field(default_factory=dict)
    expert_config: dict = field(default_factory=dict)
    vision_backend: str = 'smolvlm'
    resnet_variant: str = 'resnet50'
    resnet_feature_stage: str = 'layer3'
    resnet_pretrained: bool = False
    resnet_freeze: bool = False
    vision_grid_size: int = 8
    vision_input_normalization: str = 'minus_one_one'
    condition_type: str = 'compact'
    pretrained_condition_config: dict = field(default_factory=dict)
    connector_hidden_size: int = 960
    scale_factor: int = 4
    condition_hidden_size: int = 384
    condition_num_layers: int = 4
    condition_num_heads: int = 6
    condition_intermediate_size: int = 1536
    condition_position_encoding: str = 'fixed_2d_sincos'
    self_attn_every_n_layers: int = 2
    mask_camera: str = 'observation.images.wrist'
    target_mask_key: str = 'observation.target_mask'
    target_mask_valid_key: str = 'observation.target_mask_valid'
    mask_fusion_type: str = 'sam_dense'
    mask_in_chans: int = 16
    require_valid_mask: bool = True
    allow_empty_valid_mask: bool = True
    resize_imgs_with_padding: tuple[int, int] = (512, 512)
    max_state_dim: int = 32
    max_action_dim: int = 32
    chunk_size: int = 50
    n_action_steps: int = 5
    num_steps: int = 10
    min_period: float = .004
    max_period: float = 4.
    use_cache: bool = True
    normalization_mapping: dict[str, NormalizationMode] = field(default_factory=lambda: {
        'VISUAL': NormalizationMode.IDENTITY, 'ENV': NormalizationMode.IDENTITY,
        'STATE': NormalizationMode.MEAN_STD, 'ACTION': NormalizationMode.MEAN_STD})
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        super().__post_init__()
        for key in ('condition_hidden_size', 'condition_num_heads', 'condition_num_layers',
                    'condition_intermediate_size', 'connector_hidden_size', 'scale_factor',
                    'chunk_size', 'n_action_steps', 'num_steps', 'max_state_dim', 'max_action_dim',
                    'self_attn_every_n_layers'):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f'{key} must be a positive integer')
        if self.condition_type not in ('compact', 'pretrained_frozen'):
            raise ValueError('Unsupported condition_type')
        if self.condition_type == 'pretrained_frozen':
            pc = self.pretrained_condition_config
            for key in ('num_hidden_layers', 'num_attention_heads', 'num_key_value_heads', 'head_dim'):
                if pc.get(key) != self.expert_config.get(key):
                    raise ValueError(f'Pretrained prefix/expert geometry mismatch: {key}')
            if pc.get('hidden_size') != self.connector_hidden_size:
                raise ValueError('Pretrained prefix must preserve connector width')
            if pc.get('attention_bias') or pc.get('mlp_bias'):
                raise ValueError('Only bias-free pretrained prefix supported')
        if self.condition_hidden_size % self.condition_num_heads or self.condition_hidden_size % 4:
            raise ValueError('Condition hidden size must divide heads and be a multiple of four')
        if self.condition_position_encoding != 'fixed_2d_sincos':
            raise ValueError('Unsupported condition positional encoding')
        if self.mask_fusion_type != 'sam_dense' or self.mask_in_chans <= 0 or self.mask_in_chans % 4:
            raise ValueError('Student requires sam_dense and mask_in_chans divisible by four')
        if self.n_obs_steps != 1 or self.n_action_steps > self.chunk_size:
            raise ValueError('Invalid observation/action horizon')
        for key in ('hidden_size', 'intermediate_size', 'num_hidden_layers',
                    'num_attention_heads', 'num_key_value_heads', 'head_dim'):
            if type(self.expert_config.get(key)) is not int or self.expert_config[key] <= 0:
                raise ValueError(f'Explicit expert_config.{key} required')
        ec = self.expert_config
        if ec['num_attention_heads'] % ec['num_key_value_heads'] or ec['head_dim'] % 2:
            raise ValueError('Invalid expert head geometry')
        if self.vision_backend not in ('smolvlm', 'resnet50'):
            raise ValueError('Unsupported vision backend')
        act_r18 = self.resnet_variant == 'resnet18' and getattr(self, 'act_fusion_type', None) == 'official_joint'
        if self.resnet_variant != 'resnet50' and not act_r18:
            raise ValueError('Unsupported ResNet variant')
        if self.resnet_feature_stage != ('layer4' if act_r18 or getattr(self, 'act_native_spatial', False) else 'layer3'):
            raise ValueError('Unsupported ResNet feature stage')
        if type(self.resnet_pretrained) is not bool or type(self.resnet_freeze) is not bool:
            raise ValueError('ResNet pretrained/freeze options must be bool')
        if type(self.vision_grid_size) is not int or self.vision_grid_size not in (8, 16):
            raise ValueError('Vision grid must be 8 or 16')
        if self.vision_input_normalization not in ('imagenet', 'minus_one_one'):
            raise ValueError('Unsupported vision input normalization')
        size = self.resize_imgs_with_padding
        if self.vision_backend == 'smolvlm':
            if self.vision_grid_size != 8:
                raise ValueError('16x16 grid is supported only by the ResNet backend')
            if not self.vision_config or self.vision_config.get('patch_size', 0) <= 0:
                raise ValueError('Explicit vision configuration required')
            if self.vision_input_normalization != 'minus_one_one' or self.resnet_pretrained:
                raise ValueError('SmolVLM requires its original normalization and initialization')
            if len(size) != 2 or size[0] != size[1] or size[0] % (self.vision_config['patch_size'] * self.scale_factor):
                raise ValueError('Square image size must divide patch_size * scale_factor')
        else:
            if self.connector_hidden_size != 960:
                raise ValueError('ResNet tokens require connector_hidden_size=960')
            if tuple(size) != (512, 512) and not (getattr(self, 'act_native_spatial', False) and len(size) == 2 and all(type(n) is int and n > 0 for n in size)):
                raise ValueError('ResNet-50 layer3 requires 512x512 RGB input')
            if self.resnet_pretrained and self.vision_input_normalization != 'imagenet':
                raise ValueError('ImageNet-pretrained ResNet requires ImageNet normalization')
        if not 0 < self.min_period < self.max_period:
            raise ValueError('Invalid time embedding periods')
        if self.require_valid_mask is not True or self.allow_empty_valid_mask is not True:
            raise ValueError('Student requires valid masks, including valid empty masks')

    def validate_features(self):
        if list(self.image_features) != [self.mask_camera]:
            raise ValueError('Exactly one configured wrist camera is required')
        shape = self.image_features[self.mask_camera].shape
        if len(shape) != 3 or shape[0] != 3:
            raise ValueError('Expected RGB feature [3,H,W]')
        for key, expected in (
            (self.target_mask_key, PolicyFeature(FeatureType.ENV, (1, *shape[1:]))),
            (self.target_mask_valid_key, PolicyFeature(FeatureType.ENV, ())),
        ):
            if key in self.input_features and self.input_features[key] != expected:
                raise ValueError(f'Invalid mask feature: {key}')
            self.input_features[key] = expected
        if self.robot_state_feature is None or self.action_feature is None:
            raise ValueError('State and action features required')
        if len(self.robot_state_feature.shape) != 1 or self.robot_state_feature.shape[0] > self.max_state_dim:
            raise ValueError('State exceeds padding dimension')
        if len(self.action_feature.shape) != 1 or self.action_feature.shape[0] > self.max_action_dim:
            raise ValueError('Action exceeds padding dimension')
        for key, expected in [('VISUAL', NormalizationMode.IDENTITY), ('ENV', NormalizationMode.IDENTITY),
                              ('STATE', NormalizationMode.MEAN_STD), ('ACTION', NormalizationMode.MEAN_STD)]:
            if self.normalization_mapping.get(key) != expected:
                raise ValueError(f'Unsupported normalization for {key}')

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        path = Path(path)
        if not path.is_dir():
            raise ValueError('Student loading requires a local self-contained checkpoint')
        data = json.loads((path / 'config.json').read_text())
        if data.get('type') != 'vision_mask_flow':
            raise ValueError('Student resume rejects teacher/old policy; use explicit conversion')
        return super().from_pretrained(path, local_files_only=True)

    @property
    def observation_delta_indices(self):
        return None

    @property
    def action_delta_indices(self):
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self):
        return None

    def get_optimizer_preset(self):
        return AdamWConfig(lr=1e-4, betas=(.9, .95), eps=1e-8, weight_decay=1e-10)

    def get_scheduler_preset(self):
        return None
