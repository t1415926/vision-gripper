"""Independent identity-mask and normalization pipeline, without text steps."""
from lerobot.processor import make_default_policy_processor_steps, make_policy_processor_pipelines
from vision_arm.smolvla.processor_mask_smolvla import MaskBatchStep


def make_vision_mask_flow_pre_post_processors(config, dataset_stats=None):
    config.validate_features()
    steps = make_default_policy_processor_steps(config, dataset_stats)
    return make_policy_processor_pipelines(
        input_steps=[steps.rename_observations, MaskBatchStep(config.target_mask_key, config.target_mask_valid_key),
                     steps.add_batch_dim, steps.to_device, steps.normalize],
        output_steps=[steps.unnormalize, steps.to_cpu])
