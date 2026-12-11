"""Offline smoke worker: real tiny SmolVLM/expert/DDP, both mask architectures.

Architecture flags pass unchanged to the real wrist trainer; the original base
fixture has no mask branch. No Hub access or production checkpoint is needed.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import copy
from types import SimpleNamespace
import torch
from transformers import SmolVLMConfig, PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from lerobot.policies.smolvla import smolvlm_with_expert as upstream
from lerobot.processor import tokenizer_processor


def offline_models():
    config = SmolVLMConfig(
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                           num_attention_heads=4, image_size=16, patch_size=4),
        text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                         vocab_size=32, max_position_embeddings=128),
        scale_factor=2, image_token_id=1)
    upstream.AutoConfig.from_pretrained = lambda *a, **k: copy.deepcopy(config)
    upstream.AutoProcessor.from_pretrained = lambda *a, **k: SimpleNamespace(
        tokenizer=SimpleNamespace(fake_image_token_id=1, global_image_token_id=2))
    tokenizer = Tokenizer(WordLevel({'[UNK]': 0, '[PAD]': 1, 'Grasp': 2}, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='[UNK]', pad_token='[PAD]')
    tokenizer_processor.AutoTokenizer.from_pretrained = lambda *a, **k: fast
    torch.set_num_threads(1)


def make_base(path):
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    cfg = SmolVLAConfig(device='cpu', resize_imgs_with_padding=(16, 16), num_vlm_layers=2,
        max_state_dim=16, max_action_dim=8, expert_width_multiplier=1., chunk_size=3, n_action_steps=2,
        num_steps=2, input_features={'observation.images.wrist': PolicyFeature(FeatureType.VISUAL, (3, 256, 256)),
                                    'observation.state': PolicyFeature(FeatureType.STATE, (9,))},
        output_features={'action': PolicyFeature(FeatureType.ACTION, (7,))})
    torch.manual_seed(0)
    SmolVLAPolicy(cfg).save_pretrained(path)


if __name__ == '__main__':
    offline_models()
    if sys.argv[1] == '--make-base':
        make_base(sys.argv[2])
    else:
        from vision_arm.training.wrist_trainer import main
        main()
