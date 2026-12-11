"""Official joint fusion, latent/state influence, mask alignment, legacy reload."""
import torch
from test_act_sam import config,batch
from vision_arm.act_sam.modeling import ACTSamPolicy,OfficialJointACTHead,official_spatial_position

def test_official_joint_encoder_receives_and_fuses_latent_state_visual():
    torch.set_num_threads(2);torch.manual_seed(42)
    c=config();c.act_fusion_type='official_joint';c.act_encoder_layers=2
    head=OfficialJointACTHead(c).eval();visual=torch.randn(2,64,32);valid=torch.ones(2,64,dtype=torch.bool)
    state=torch.randn(2,9);captured=[]
    hook=head.transformer.encoder.register_forward_hook(lambda module,args,out:captured.append(out.detach().clone()))
    x,_,_=head(visual,valid,state);head(visual,valid,state+1)
    assert captured[0].shape==(66,2,32)
    assert not torch.allclose(captured[0][2:],captured[1][2:]),'visual tokens must read state'
    with torch.no_grad():head.latent_projection.bias.add_(.5)
    y,_,_=head(visual,valid,state)
    assert not torch.allclose(captured[0][2:],captured[2][2:]),'visual tokens must read z'
    assert not torch.allclose(x,y);hook.remove()
    assert x.shape==(2,50,7)
    a=torch.randn(2,50,7);pad=torch.arange(50)[None].expand(2,-1)>25
    changed=a.clone();changed[pad]=1000
    torch.manual_seed(9);out,mu,lv=head(visual,valid,state,a,pad)
    torch.manual_seed(9);other,m2,v2=head(visual,valid,state,changed,pad)
    torch.testing.assert_close(out,other,atol=0,rtol=0)
    torch.testing.assert_close(mu,m2,atol=0,rtol=0)
    loss=out.square().mean()+(-.5*(1+lv-mu.square()-lv.exp()).sum(1)).mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    # Repeat prior without demonstration actions is deterministic.
    p1,_,_=head(visual,valid,state);p2,_,_=head(visual,valid,state)
    torch.testing.assert_close(p1,p2,atol=0,rtol=0)

def test_official_position_shape_and_axes():
    pos=official_spatial_position(8,8,32,'cpu')
    assert pos.shape==(1,32,8,8) and torch.isfinite(pos).all()
    torch.testing.assert_close(pos[0,:16,:,0],pos[0,:16,:,7])
    torch.testing.assert_close(pos[0,16:,0,:],pos[0,16:,7,:])
    assert not torch.equal(pos[0,:16,0,:],pos[0,:16,7,:])
    assert not torch.equal(pos[0,16:,:,0],pos[0,16:,:,7])

def test_joint_policy_mask_backward_strict_reload(tmp_path):
    torch.set_num_threads(2);torch.manual_seed(42)
    c=config();c.act_fusion_type='official_joint';c.act_encoder_layers=2
    policy=ACTSamPolicy(c).eval();b=batch();b['observation.target_mask'][1,:,60:100,110:160]=1
    assert not hasattr(policy.model,'condition_encoder') and not hasattr(policy.model,'state_proj')
    image,mask,state=policy.prepare_observation(b)
    raw=policy.model.embed_image(image);fused=policy.model.mask_fusion(raw,mask,(8,8))
    torch.testing.assert_close(raw[0],fused[0],atol=0,rtol=0)
    memory,valid=policy.model.encode_condition(image,mask,state)
    assert memory.shape==(2,64,32) and valid.all()
    loss,metrics=policy(b);loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(v).all() for v in metrics.values())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.parameters() if p.requires_grad)
    assert any(p.grad.abs().sum()>0 for p in policy.model.mask_fusion.parameters())
    before=policy.predict_action_chunk(b);policy.save_pretrained(tmp_path)
    restored=ACTSamPolicy.from_pretrained(tmp_path)
    assert restored.config.act_fusion_type=='official_joint'
    torch.testing.assert_close(before,restored.predict_action_chunk(b),atol=0,rtol=0)

def test_resnet18_joint_backbone_and_checkpoint(tmp_path):
    torch.set_num_threads(2);torch.manual_seed(42)
    c=config();c.act_fusion_type='official_joint';c.act_encoder_layers=2
    c.resnet_variant='resnet18';c.resnet_feature_stage='layer4';c.__post_init__()
    policy=ACTSamPolicy(c).eval();b=batch()
    with torch.no_grad():
        image,mask,state=policy.prepare_observation(b)
        assert policy.model.embed_image(image).shape==(2,64,960)
        before=policy.predict_action_chunk(b)
    assert policy.model.resnet_encoder.backbone.layer4[0].conv1.out_channels==512
    policy.save_pretrained(tmp_path);restored=ACTSamPolicy.from_pretrained(tmp_path)
    assert restored.config.resnet_variant=='resnet18' and restored.config.resnet_feature_stage=='layer4'
    torch.testing.assert_close(before,restored.predict_action_chunk(b),atol=0,rtol=0)
