"""ACT A invariants: padding, latent isolation, retained fusion, strict reload."""
import copy
from pathlib import Path
import pytest
import torch
from lerobot.configs import FeatureType,PolicyFeature
from vision_arm.act_sam.configuration import ACTSamConfig
from vision_arm.act_sam.modeling import ACTHead,ACTSamPolicy
from vision_arm.vision_mask_flow.modeling import VisionMaskFlowModel

def config():
    return ACTSamConfig(device='cpu',vision_backend='resnet50',resnet_pretrained=False,
        input_features={'observation.images.wrist':PolicyFeature(FeatureType.VISUAL,(3,256,256)),
                        'observation.state':PolicyFeature(FeatureType.STATE,(9,))},
        output_features={'action':PolicyFeature(FeatureType.ACTION,(7,))},
        expert_config=dict(hidden_size=720,intermediate_size=2048,num_hidden_layers=16,num_attention_heads=15,num_key_value_heads=5,head_dim=64),
        act_hidden_size=32,act_heads=4,act_ffn=64,act_decoder_layers=2,act_posterior_layers=2,act_dropout=0.)

def batch():
    return {'observation.images.wrist':torch.rand(2,3,256,256),
            'observation.target_mask':torch.zeros(2,1,256,256),
            'observation.target_mask_valid':torch.ones(2,dtype=torch.bool),
            'observation.state':torch.randn(2,9),'action':torch.randn(2,50,7),
            'action_is_pad':torch.arange(50)[None].expand(2,-1)>35}

def test_head_shapes_padding_and_prior_isolation():
    c=config();head=ACTHead(c).eval();memory=torch.randn(2,65,384);valid=torch.ones(2,65,dtype=torch.bool)
    state=torch.randn(2,9);a=torch.randn(2,50,7);pad=torch.arange(50)[None].expand(2,-1)>20
    z,mu,lv=head.encode_posterior(state,a,pad)
    assert z.shape==mu.shape==lv.shape==(2,32)
    changed=a.clone();changed[pad]=1000
    _,m2,v2=head.encode_posterior(state,changed,pad)
    torch.testing.assert_close(mu,m2,atol=0,rtol=0);torch.testing.assert_close(lv,v2,atol=0,rtol=0)
    x,_,_=head(memory,valid,state);y,_,_=head(memory,valid,state)
    assert x.shape==(2,50,7);torch.testing.assert_close(x,y,atol=0,rtol=0)
    blocked=valid.clone();blocked[:,10:15]=False;other=memory.clone();other[:,10:15]+=1000
    x,_,_=head(memory,blocked,state);y,_,_=head(other,blocked,state)
    torch.testing.assert_close(x,y,atol=0,rtol=0)
    loss=x.square().mean();loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in head.parameters() if p.grad is not None)

@pytest.fixture
def policy():
    torch.set_num_threads(2);torch.manual_seed(42)
    return ACTSamPolicy(config()).eval()

def test_condition_fusion_and_mask_contract(policy):
    b=batch();b['observation.target_mask'][1,:,60:100,110:160]=1
    image,target,state=policy.prepare_observation(b)
    assert image.shape==(2,3,512,512) and target.shape==(2,1,512,512) and state.shape==(2,32)
    fusion=policy.model.mask_fusion
    visual=torch.randn(2,64,960)
    out=fusion(visual,target,(8,8))
    torch.testing.assert_close(out[0],visual[0],atol=0,rtol=0)
    torch.testing.assert_close(out[1:],fusion(visual[1:],target[1:],(8,8)),atol=1e-6,rtol=1e-6)
    out[1].square().mean().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in fusion.parameters())
    with torch.no_grad():
        x=policy.model.encode_condition(image,target,state)
        y=VisionMaskFlowModel.encode_condition(policy.model,image,target,state)
    assert x[0].shape==(2,65,384);assert x[1].shape==(2,65)
    for u,v in zip(x,y):torch.testing.assert_close(u,v,atol=0,rtol=0)
    for key in ('observation.target_mask','observation.target_mask_valid'):
        broken=dict(b);broken.pop(key)
        with pytest.raises(ValueError):policy.prepare_observation(broken)
    broken=dict(b);broken['observation.target_mask_valid']=torch.tensor([True,False])
    with pytest.raises(ValueError):policy.prepare_observation(broken)
    broken=dict(b);broken['observation.target_mask']=torch.full((2,1,256,256),float('nan'))
    with pytest.raises(ValueError):policy.prepare_observation(broken)

def test_loss_padding_backward_and_checkpoint(policy,tmp_path):
    b=batch();policy.eval()
    torch.manual_seed(77);x,m=policy(b,reduction='none')
    changed=dict(b);changed['action']=b['action'].clone();changed['action'][b['action_is_pad']]=1000
    torch.manual_seed(77);y,n=policy(changed,reduction='none')
    torch.testing.assert_close(x,y,atol=0,rtol=0)
    assert all(torch.isfinite(v).all() for v in m.values())
    x.mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in policy.parameters() if p.grad is not None)
    opt=torch.optim.AdamW(policy.parameters(),lr=1e-4);opt.step()
    before=policy.predict_action_chunk(b);policy.save_pretrained(tmp_path)
    torch.save(opt.state_dict(),tmp_path/'optimizer.pt')
    restored=ACTSamPolicy.from_pretrained(tmp_path)
    torch.testing.assert_close(before,restored.predict_action_chunk(b),atol=0,rtol=0)
    opt2=torch.optim.AdamW(restored.parameters(),lr=1e-4);opt2.load_state_dict(torch.load(tmp_path/'optimizer.pt',weights_only=True))
    assert len(opt2.state)==len(opt.state)
    assert all(int(s['step'])==1 for s in opt2.state.values())
    assert not hasattr(restored.model,'prefix_adapters') and not hasattr(restored.model,'action_expert')


def test_camera_delta_actions_rotate_back_to_base():
    from types import SimpleNamespace
    from scipy.spatial.transform import Rotation
    from vision_arm.act_sam.adapter import ACTSamAdapter
    adapter=object.__new__(ACTSamAdapter);adapter.cfg=SimpleNamespace(action_frame='camera',action_representation='delta');adapter.current_R_base_cam=None
    rotation=Rotation.from_euler('z',90,degrees=True).as_matrix()
    observation=SimpleNamespace();adapter.set_execution_context({'R_base_cam':rotation})
    action=torch.tensor([1.,0.,0.,0.,1.,0.,-1.]).numpy()
    executed=adapter.executed_action(observation,action)
    torch.testing.assert_close(torch.from_numpy(executed[:3]),torch.tensor([0.,1.,0.]),atol=1e-6,rtol=0)
    torch.testing.assert_close(torch.from_numpy(executed[3:6]),torch.tensor([-1.,0.,0.]),atol=1e-6,rtol=0)
    assert executed[6]==-1
    adapter.cfg.action_frame='base'
    assert (adapter.executed_action(SimpleNamespace(),action)==action).all()
    adapter.cfg.action_frame='camera'
    adapter.set_execution_context(None)
    with pytest.raises(ValueError,match='current calibrated'):
        adapter.executed_action(SimpleNamespace(),action)
