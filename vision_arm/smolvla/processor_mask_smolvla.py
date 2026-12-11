"""Retain upstream processors and batch the two additional identity inputs."""
from dataclasses import dataclass

from lerobot.processor import ObservationProcessorStep, ProcessorStepRegistry
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors


@ProcessorStepRegistry.register(name='vision_arm_mask_batch')
@dataclass
class MaskBatchStep(ObservationProcessorStep):
    mask_key: str = 'observation.target_mask'
    valid_key: str = 'observation.target_mask_valid'

    def observation(self, observation):
        observation = dict(observation)
        for key, unbatched_ndim in ((self.mask_key, 3), (self.valid_key, 0)):
            if key not in observation:
                raise ValueError(f'Missing required observation: {key}')
            value = observation[key]
            if value.ndim == unbatched_ndim:
                observation[key] = value.unsqueeze(0)
            elif value.ndim != unbatched_ndim + 1:
                raise ValueError(f'Unexpected rank for {key}')
        return observation

    def transform_features(self, features):
        return features

    def get_config(self):
        return {'mask_key': self.mask_key, 'valid_key': self.valid_key}


def make_mask_smolvla_pre_post_processors(config, dataset_stats=None):
    config.validate_features()
    pre, post = make_smolvla_pre_post_processors(config, dataset_stats)
    pre.steps.insert(1, MaskBatchStep(config.target_mask_key, config.target_mask_valid_key))
    return pre, post
