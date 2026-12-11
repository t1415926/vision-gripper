"""Equivalent inference preparation, rejected bad inputs, and unchanged strict path."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from lerobot.configs import FeatureType, PolicyFeature
from vision_arm.direct_action_motion.modeling import DirectActionMotionConfig, DirectActionMotionPolicy
from vision_arm.direct_action_motion.inference import DirectActionInference
from vision_arm.vision_mask_flow.processor import make_vision_mask_flow_pre_post_processors


def setup(hw, output):
    torch.set_num_threads(2)
    cfg=DirectActionMotionConfig(device="cpu",resnet_pretrained=False,resnet_freeze=False,
        resize_imgs_with_padding=output,condition_hidden_size=24,condition_num_heads=4,
        condition_num_layers=1,condition_intermediate_size=48,
        expert_config=dict(hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8),
        input_features={"observation.images.wrist":PolicyFeature(FeatureType.VISUAL,(3,*hw)),
                        "observation.state":PolicyFeature(FeatureType.STATE,(9,))},
        output_features={"action":PolicyFeature(FeatureType.ACTION,(7,))})
    policy=DirectActionMotionPolicy(cfg).eval()
    stats={"observation.state":{"mean":torch.arange(9).float()*.1,"std":torch.arange(9).float()*.1+.5}}
    pre,_=make_vision_mask_flow_pre_post_processors(cfg,stats)
    return policy,pre,DirectActionInference(policy,pre)


def observation(hw):
    rng=np.random.default_rng(42)
    return SimpleNamespace(rgb=rng.integers(0,256,(*hw,3),dtype=np.uint8),
        mask=rng.integers(0,2,hw,dtype=np.uint8),state=rng.normal(size=9).astype(np.float32))


def reference(pre,o,motion):
    b=pre({"observation.images.wrist":torch.from_numpy(o.rgb.copy()).permute(2,0,1),
        "observation.target_mask":torch.from_numpy(o.mask[None].copy()).float(),
        "observation.target_mask_valid":torch.tensor(True),"observation.state":torch.from_numpy(o.state.copy())})
    b["observation.motion_increments"]=torch.from_numpy(motion.copy())[None]
    return b


@pytest.mark.parametrize("hw,output",[((256,256),(512,512)),((16,24),(512,512)),((512,512),(512,512))])
def test_preparation_preserves_geometry_normalization_and_empty_masks(hw,output):
    policy,pre,runtime=setup(hw,output);o=observation(hw);motion=np.zeros((5,6),np.float32)
    for mask in [o.mask.copy(),np.zeros(hw,np.uint8),np.ones(hw,np.uint8),np.eye(*hw,dtype=np.uint8)]:
        o.mask=mask;b=reference(pre,o,motion);image,target,state=policy.prepare_observation(b)
        prepared=runtime._prepare(o,motion)
        expected=((image.float()+1.)*.5-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
        torch.testing.assert_close(prepared[0],expected,rtol=0,atol=0)
        torch.testing.assert_close(prepared[1],F.interpolate(target,size=(32,32),mode="area"),rtol=0,atol=0)
        torch.testing.assert_close(prepared[2],state,rtol=0,atol=0)
        assert prepared[-1].item()==bool(mask.any())
        np.testing.assert_array_equal(o.mask,mask)


def test_cpu_prediction_equal_and_strict_policy_still_validates():
    policy,pre,runtime=setup((16,16),(512,512));o=observation((16,16));motion=np.zeros((5,6),np.float32)
    for empty in (False,True):
        if empty:o.mask[:]=0
        b=reference(pre,o,motion)
        with torch.inference_mode():expected=policy.predict_action_chunk(b)
        actual=runtime._forward(runtime._prepare(o,motion))
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    b["observation.motion_increments"][0,0,0]=float("nan")
    with pytest.raises(ValueError):policy.predict_action_chunk(b)
    policy.train()
    with pytest.raises(RuntimeError):runtime._forward(runtime._prepare(o,motion))


def test_rejects_bad_inputs_before_device_preprocessor():
    policy,pre,runtime=setup((16,16),(512,512));motion=np.zeros((5,6),np.float32)
    def forbidden(*args,**kwargs):raise AssertionError("Invalid input reached H2D")
    runtime.preprocessor=forbidden
    for kind in ["rgb_shape","rgb_dtype","mask_shape","mask_range","mask_dtype","state_shape","state_nan","state_overflow","motion_nan","motion_shape","invalid_mask"]:
        o=observation((16,16));m=motion.copy();valid=True
        if kind=="rgb_shape":o.rgb=o.rgb[:8]
        elif kind=="rgb_dtype":o.rgb=o.rgb.astype(float)
        elif kind=="mask_shape":o.mask=o.mask[:8]
        elif kind=="mask_range":o.mask[0,0]=2
        elif kind=="mask_dtype":o.mask=o.mask.astype(float)
        elif kind=="state_shape":o.state=o.state[:8]
        elif kind=="state_nan":o.state[0]=np.nan
        elif kind=="state_overflow":o.state[0]=np.finfo(np.float32).max
        elif kind=="motion_nan":m[0,0]=np.nan
        elif kind=="motion_shape":m=m[:4]
        elif kind=="invalid_mask":valid=False
        with pytest.raises(ValueError):runtime._prepare(o,m,mask_valid=valid)


def test_general_geometry_still_rejects_vanished_target():
    policy,pre,runtime=setup((1024,1024),(512,512));o=observation((1024,1024));o.mask[:]=0;o.mask[1,1]=1
    with pytest.raises(ValueError,match="vanished"):runtime._prepare(o,np.zeros((5,6),np.float32))
