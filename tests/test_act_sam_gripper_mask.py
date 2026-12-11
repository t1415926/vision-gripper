import torch
from test_act_sam import config, batch
from vision_arm.act_sam.modeling import ACTSamPolicy


def test_gripper_branch_15x20_zero_effect_initialization_and_backward():
    torch.set_num_threads(2)
    torch.manual_seed(31)
    c=config()
    c.act_fusion_type='official_joint'
    c.act_native_spatial=True
    c.resnet_variant='resnet18'
    c.resnet_feature_stage='layer4'
    c.resize_imgs_with_padding=(480,640)
    c.resnet_freeze=True
    c.gripper_mask_enabled=True
    c.act_encoder_layers=1
    c.__post_init__()
    policy=ACTSamPolicy(c)
    b={k:v[:1] for k,v in batch().items()}
    b['observation.target_mask'][:,:,60:100,110:160]=1
    b['observation.gripper_mask']=torch.zeros_like(b['observation.target_mask'])
    b['observation.gripper_mask'][:,:,30:70,80:120]=1
    b['observation.gripper_mask_valid']=torch.ones(1,dtype=torch.bool)
    image,target,state,gripper=policy.prepare_observation(b)
    assert c.spatial_grid_hw==(15,20)
    rgb=policy.model.embed_image(image)
    old=policy.model.mask_fusion(rgb,target,c.spatial_grid_hw)
    target_feature=policy.model.mask_fusion.mask_downscaling(
        torch.nn.functional.interpolate(target.float(),size=(60,80),mode='area'))
    gripper_feature=policy.model.gripper_mask_fusion.mask_downscaling(
        torch.nn.functional.interpolate(gripper.float(),size=(60,80),mode='area'))
    new=policy.model.three_way_fusion(rgb,target_feature,gripper_feature,c.spatial_grid_hw)
    torch.testing.assert_close(new,old,atol=5e-6,rtol=5e-6)
    loss,_=policy(b)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.model.gripper_mask_fusion.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in policy.model.three_way_fusion.parameters())
