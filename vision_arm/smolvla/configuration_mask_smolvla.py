from dataclasses import dataclass

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig


@PreTrainedConfig.register_subclass('mask_smolvla')
@dataclass
class MaskSmolVLAConfig(SmolVLAConfig):
    mask_camera: str = 'observation.images.agentview'
    target_mask_key: str = 'observation.target_mask'
    target_mask_valid_key: str = 'observation.target_mask_valid'
    require_valid_mask: bool = True
    mask_init_std: float = 0.02
    mask_fusion_type: str = 'occupancy_linear'
    mask_in_chans: int = 16
    allow_empty_valid_mask: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.mask_fusion_type not in ('occupancy_linear', 'sam_dense'):
            raise ValueError('Unknown mask_fusion_type')
        if type(self.mask_in_chans) is not int or self.mask_in_chans <= 0 or self.mask_in_chans % 4:
            raise ValueError('mask_in_chans must be a positive integer divisible by 4')
        if self.mask_init_std <= 0:
            raise ValueError('mask_init_std must be positive')
        if self.n_obs_steps != 1 or self.empty_cameras != 0:
            raise ValueError('Mask baseline supports one observation and no empty cameras')
        if self.target_mask_key == self.target_mask_valid_key or any(
            not key.startswith('observation.') or key.startswith('observation.images.')
            for key in (self.target_mask_key, self.target_mask_valid_key)
        ):
            raise ValueError('Use distinct non-image observation keys for mask and validity')
        self.normalization_mapping = dict(self.normalization_mapping)
        self.normalization_mapping[FeatureType.ENV] = NormalizationMode.IDENTITY

    def validate_features(self):
        super().validate_features()
        if list(self.image_features) != [self.mask_camera]:
            raise ValueError('Mask baseline requires exactly the configured RGB camera')
        shape = self.image_features[self.mask_camera].shape
        if len(shape) != 3 or shape[0] != 3:
            raise ValueError('Expected RGB feature [3,H,W]')
        for key, expected in (
            (self.target_mask_key, PolicyFeature(FeatureType.ENV, (1, *shape[1:]))),
            (self.target_mask_valid_key, PolicyFeature(FeatureType.ENV, ())),
        ):
            if key in self.input_features and self.input_features[key] != expected:
                raise ValueError(f'Invalid mask input feature: {key}')
            self.input_features[key] = expected
