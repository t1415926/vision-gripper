"""Native rectangular ACT maps, aligned Mask resize, gradient and saved geometry."""
import pytest
import torch
from test_act_sam import config,batch
from vision_arm.act_sam.modeling import ACTSamPolicy

@pytest.mark.parametrize('variant,size,grid',[('resnet18',(480,640),(15,20)),('resnet50',(480,640),(15,20)),('resnet18',(512,512),(16,16))])
def test_native_geometry_and_saved_reload(variant,size,grid,tmp_path):
    torch.set_num_threads(2);torch.manual_seed(42)
    c=config();c.act_fusion_type='official_joint';c.act_native_spatial=True
    c.resnet_variant=variant;c.resnet_feature_stage='layer4';c.resize_imgs_with_padding=size;c.resnet_freeze=True;c.act_encoder_layers=1;c.__post_init__()
    p=ACTSamPolicy(c).eval();b={k:v[:1] for k,v in batch().items()}
    b['observation.target_mask'][:,:,60:100,110:160]=1
    b['observation.images.wrist']=b['observation.target_mask'].expand(-1,3,-1,-1).clone()
    image,mask,state=p.prepare_observation(b)
    assert image.shape==(1,3,*size) and mask.shape==(1,1,*size)
    assert c.spatial_grid_hw==grid
    # Same geometry for RGB and nearest Mask, with only boundary interpolation differences.
    assert ((image[:,0:1]>0).float()-mask).abs().mean()<.005
    feature=[];h=p.model.resnet_encoder.backbone.layer4.register_forward_hook(lambda m,a,o:feature.append(o.shape[-2:]))
    memory,valid=p.model.encode_condition(image,mask,state);h.remove()
    assert tuple(feature[0])==grid and memory.shape==(1,grid[0]*grid[1],32) and valid.all()
    loss,_=p(b);loss.backward();assert torch.isfinite(loss)
    for mod in (p.model.resnet_encoder.projection,p.model.mask_fusion,p.model.visual_projection,p.model.act):
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in mod.parameters())
    before=p.predict_action_chunk(b);p.save_pretrained(tmp_path)
    restored=ACTSamPolicy.from_pretrained(tmp_path)
    assert restored.config.act_native_spatial and tuple(restored.config.resize_imgs_with_padding)==size
    torch.testing.assert_close(before,restored.predict_action_chunk(b),atol=0,rtol=0)
