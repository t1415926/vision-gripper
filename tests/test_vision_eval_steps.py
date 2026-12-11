"""Inference step overrides must preserve strict loading and model geometry."""
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from vision_arm.validation.adapters import VisionMaskFlowAdapter
from vision_arm.vision_mask_flow.configuration import VisionMaskFlowConfig
from vision_arm.vision_mask_flow.modeling import VisionMaskFlowPolicy
CP='outputs/training-runs/vision-resnet50-imagenet-4gpu-20261105-150649/checkpoints/step-00050000'
from pathlib import Path
pytestmark = pytest.mark.skipif(not (Path(CP)/'COMPLETE').exists(), reason='Requires remote evaluation checkpoint')
@pytest.mark.parametrize('steps',[10,5,2,1])
def test_steps_apply_only_after_strict_load(steps):
    stored=VisionMaskFlowConfig.from_pretrained(CP)
    def load(path,config):
        assert config.num_steps==stored.num_steps
        return SimpleNamespace(config=config,model=SimpleNamespace(config=config))
    with patch.object(VisionMaskFlowPolicy,'from_pretrained',side_effect=load):
        adapter=VisionMaskFlowAdapter();adapter.load(dict(checkpoint=CP,device='cpu',num_steps=steps))
    assert adapter.checkpoint_num_steps==stored.num_steps
    assert adapter.cfg.num_steps==steps
    assert adapter.policy.model.config.num_steps==steps
    assert VisionMaskFlowConfig.from_pretrained(CP).num_steps==stored.num_steps
@pytest.mark.parametrize('bad',[0,-1,True,1.5,'2'])
def test_reject_invalid_steps_before_loading(bad):
    with patch.object(VisionMaskFlowPolicy,'from_pretrained') as load:
        with pytest.raises(ValueError,match='positive integer'):
            VisionMaskFlowAdapter().load(dict(checkpoint=CP,device='cpu',num_steps=bad))
        load.assert_not_called()
def test_chunk_stays_strict():
    with pytest.raises(ValueError,match='chunk_size'):
        VisionMaskFlowAdapter().load(dict(checkpoint=CP,chunk_size=49,device='cpu'))
