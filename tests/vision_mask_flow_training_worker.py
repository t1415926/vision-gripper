"""Tiny real teacher conversion fixture and shared student trainer worker."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
torch.set_num_threads(1)

if __name__ == '__main__':
    if sys.argv[1] == '--make-teacher':
        from wrist_training_worker import offline_models
        offline_models()
        from lerobot.policies.smolvla import smolvlm_with_expert as upstream
        from vision_arm.smolvla.modeling_mask_smolvla import MaskSmolVLAPolicy
        from vision_arm.smolvla.configuration_mask_smolvla import MaskSmolVLAConfig
        from lerobot.configs import FeatureType, PolicyFeature
        path, manifest = Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text())
        cfg = MaskSmolVLAConfig(device='cpu', resize_imgs_with_padding=(16, 16), num_vlm_layers=2,
            max_state_dim=16, max_action_dim=8, expert_width_multiplier=1., chunk_size=3, n_action_steps=2,
            num_steps=2, mask_camera='observation.images.wrist', mask_fusion_type='sam_dense',
            add_image_special_tokens=False,
            allow_empty_valid_mask=True, input_features={
                'observation.images.wrist': PolicyFeature(FeatureType.VISUAL, (3, 256, 256)),
                'observation.state': PolicyFeature(FeatureType.STATE, (9,))},
            output_features={'action': PolicyFeature(FeatureType.ACTION, (7,))})
        torch.manual_seed(0)
        MaskSmolVLAPolicy(cfg).save_pretrained(path)
        stats = {k: {f: torch.tensor(v[f], dtype=torch.float32) for f in ('mean', 'std')}
                 for k, v in manifest['normalization'].items()}
        torch.save(stats, path / 'normalization_stats.pt')
        (path / 'COMPLETE').write_text('Tiny test teacher fixture\n')
        (path / 'vlm_config.json').write_text(upstream.AutoConfig.from_pretrained('unused').to_json_string())
    else:
        # Only conversion receives local metadata/compact condition overrides.
        # Student resume uses its saved self-contained configuration directly.
        from vision_arm.vision_mask_flow import conversion
        original = conversion.from_teacher_checkpoint
        def convert(path, **kwargs):
            return original(path, vlm_config_path=Path(path) / 'vlm_config.json',
                            condition_hidden_size=24, condition_num_layers=2,
                            condition_num_heads=4, condition_intermediate_size=48, **kwargs)
        conversion.from_teacher_checkpoint = convert
        from vision_arm.training.wrist_trainer import main
        main()
