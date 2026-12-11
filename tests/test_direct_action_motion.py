"""Causality, modality fusion, architecture isolation, padding and gradient checks."""
import inspect
import json
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from lerobot.configs import FeatureType, PolicyFeature
from vision_arm.direct_action_motion.motion import estimate_velocity, motion_increments, PoseHistory
from vision_arm.direct_action_motion.modeling import (DirectActionMotionConfig, DirectActionMotionPolicy,
    MotionConditionEncoder,masked_action_mse)
from vision_arm.direct_action_motion.training import MotionWristDataset, MotionPreprocessor
from vision_arm.vision_mask_flow.configuration import VisionMaskFlowConfig
from vision_arm.training.wrist_trainer import arguments, resolve_mask_architecture


def config(**overrides):
    values=dict(device="cpu",push_to_hub=False,resnet_pretrained=False,resnet_freeze=False,
        condition_hidden_size=24,condition_num_heads=4,condition_num_layers=1,condition_intermediate_size=48,
        expert_config=dict(hidden_size=32,intermediate_size=64,num_hidden_layers=2,
            num_attention_heads=4,num_key_value_heads=2,head_dim=8),
        input_features={"observation.images.wrist":PolicyFeature(FeatureType.VISUAL,(3,16,16)),
                        "observation.state":PolicyFeature(FeatureType.STATE,(9,))},
        output_features={"action":PolicyFeature(FeatureType.ACTION,(7,))})
    values.update(overrides)
    return DirectActionMotionConfig(**values)


def batch(device="cpu"):
    return {"observation.images.wrist":torch.rand(1,3,16,16,device=device),
            "observation.target_mask":torch.ones(1,1,16,16,device=device),
            "observation.target_mask_valid":torch.ones(1,dtype=torch.bool,device=device),
            "observation.state":torch.randn(1,9,device=device),
            "observation.motion_increments":torch.randn(1,5,6,device=device),
            "action":torch.randn(1,5,7,device=device),
            "action_is_pad":torch.tensor([[False,False,False,True,True]],device=device)}


def test_velocity_history_rotation_time_filter_and_tokens():
    t=np.arange(4)*.05
    p=np.stack([t*.2,t*0,t*0],-1)
    q=Rotation.from_rotvec(np.stack([t*0,t*0,t*.4],-1)).as_quat()
    v=estimate_velocity(p,q,t)
    np.testing.assert_allclose(v,[.175,0,0,0,0,.35],atol=1e-6)
    tokens=motion_increments(v)
    assert tokens.shape==(5,6)
    for row in tokens: np.testing.assert_array_equal(row,tokens[0])
    assert not np.array_equal(tokens,motion_increments(np.zeros(6)))
    history=PoseHistory()
    for i in range(4): online=history.observe(p[i],q[i],t[i])
    np.testing.assert_array_equal(online,tokens)
    np.testing.assert_array_equal(history.observe(p[-1],q[-1],t[-1]),tokens)
    history.reset()
    np.testing.assert_array_equal(history.observe(p[0],q[0],t[0]),np.zeros((5,6)))
    with pytest.raises(ValueError): estimate_velocity(p[:2],q[:2],[0,0])
    with pytest.raises(ValueError): estimate_velocity(p[:2],q[:2],[1,0])
    np.testing.assert_array_equal(estimate_velocity(p[:2],q[:2],[0,.2]),np.zeros(6))
    np.testing.assert_allclose(estimate_velocity([[0,0,0],[100,0,0]],q[:2],[0,.05])[0],.25)
    np.testing.assert_allclose(estimate_velocity(p,q*np.array([1,-1,1,-1])[:,None],t),v,atol=1e-6)


def test_condition_shape_types_positions_full_interaction():
    torch.set_num_threads(2)
    encoder=MotionConditionEncoder(config()).eval()
    v,s,m=torch.randn(2,64,960),torch.randn(2,960),torch.randn(2,5,6)
    out,valid=encoder(v,s,m)
    assert out.shape==(2,70,24) and valid.all()
    assert not encoder.attention_mask("cpu").any()
    assert len(torch.unique(encoder.time_positions,dim=0))==5
    out2,_=encoder(v,s+1,m+1)
    assert not torch.equal(out[:,:64],out2[:,:64])
    # Both motion and state must influence visual tokens through attention.
    out3,_=encoder(v,s,m+1);out4,_=encoder(v,s+1,m)
    assert not torch.equal(out[:,:64],out3[:,:64])
    assert not torch.equal(out[:,:64],out4[:,:64])


def test_masked_loss_excludes_padding_and_counts():
    p=torch.ones(2,5,7,requires_grad=True);a=torch.zeros_like(p)
    pad=torch.tensor([[False,True,True,True,True],[False,False,False,False,False]])
    a=a.detach();a[0,1:]=100
    assert masked_action_mse(p,a,pad).item()==1
    masked_action_mse(p,a,pad).backward()
    assert (p.grad[0,1:]==0).all()
    assert masked_action_mse(p,a,torch.ones_like(pad)).item()==0
    torch.testing.assert_close(masked_action_mse(p,a,pad,"none"),torch.ones(2))


def test_cpu_forward_backward_all_parameters_and_strict_checkpoint(tmp_path):
    torch.set_num_threads(2)
    policy=DirectActionMotionPolicy(config())
    b=batch()
    loss,_=policy(b);loss.backward()
    missing=[n for n,p in policy.named_parameters() if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
    assert missing==[]
    assert not hasattr(policy.model,"action_expert")
    assert policy.predict_action_chunk(b).shape==(1,5,7)
    expected=policy.predict_action_chunk(b)
    cp=tmp_path/"direct"
    policy.save_pretrained(cp)
    assert json.loads((cp/"config.json").read_text())["type"]=="direct_action_motion"
    loaded=DirectActionMotionPolicy.from_pretrained(cp)
    torch.testing.assert_close(loaded.predict_action_chunk(b),expected,rtol=0,atol=0)
    with pytest.raises(ValueError): VisionMaskFlowConfig.from_pretrained(cp)
    with pytest.raises(ValueError): DirectActionMotionPolicy.from_pretrained(cp,strict=False)
    with pytest.raises(FileExistsError): policy.save_pretrained(cp)
    del b["observation.motion_increments"]
    with pytest.raises(ValueError): policy.predict_action_chunk(b)


def test_cli_new_initialization_and_old_defaults():
    base=["--manifest","m","--output","o","--policy-type","direct_action_motion","--chunk-size","5","--n-action-steps","5"]
    args=arguments(base);resolve_mask_architecture(args)
    assert args.mask_fusion_type=="sam_dense"
    with pytest.raises(SystemExit): arguments(base+["--resume","flow"])
    with pytest.raises(SystemExit): arguments(base+["--teacher-checkpoint","flow"])
    old=arguments(["--manifest","m","--output","o","--base-checkpoint","x"])
    assert old.policy_type=="mask_smolvla" and old.chunk_size==50
    with pytest.raises(ValueError): config(chunk_size=50)


def test_dataset_causal_episode_boundary_and_online_parity(tmp_path):
    import h5py
    from vision_arm.training.wrist_data import CAMERA
    episodes=[]
    for ep in range(2):
        path=tmp_path/f"{ep}.h5"
        with h5py.File(path,"w") as f:
            f["observations/wrist_rgb"]=np.zeros((7,16,16,3),np.uint8)
            f["observations/wrist_mask"]=np.ones((7,16,16),np.uint8)
            f["observations/wrist_mask_valid"]=np.ones(7,bool)
            f["observations/wrist_mask_status"]=np.zeros(7,np.uint8)
            f["observations/joint_pos"]=np.zeros((7,7),np.float32)
            f["observations/gripper_qpos"]=np.zeros((7,2),np.float32)
            f["observations/eef_pos"]=np.stack([np.arange(7)*.01+ep*100,np.zeros(7),np.zeros(7)],-1)
            f["observations/eef_quat"]=np.tile([0,0,0,1.],(7,1))
            f["observations/sim_time"]=np.arange(7)*.05
            f["actions/control"]=np.zeros((6,7),np.float32)
        st=path.stat()
        episodes.append(dict(path=str(path),transitions=6,split="train",instruction="",episode_id=str(ep),size=st.st_size,mtime_ns=st.st_mtime_ns))
    manifest=dict(state_fields=["joint_pos","gripper_qpos"],camera=CAMERA,episodes=episodes,control_hz=20)
    ds=MotionWristDataset(manifest,"train",5)
    np.testing.assert_array_equal(ds[0]["observation.motion_increments"],ds[6]["observation.motion_increments"])
    first=ds[2]["observation.motion_increments"].clone()
    history=PoseHistory()
    for i in range(3): online=history.observe([i*.01,0,0],[0,0,0,1],i*.05)
    np.testing.assert_array_equal(first,online)
    assert ds[5]["action_is_pad"].tolist()==[False,True,True,True,True]
    ds.close()
    # Modify ONLY future poses and all future action labels; current condition must be identical.
    with h5py.File(episodes[0]["path"],"r+") as f:
        f["observations/eef_pos"][3:]=999
        f["actions/control"][:]=.9
    st=Path(episodes[0]["path"]).stat()
    episodes[0].update(size=st.st_size,mtime_ns=st.st_mtime_ns)
    ds=MotionWristDataset(manifest,"train",5)
    torch.testing.assert_close(ds[2]["observation.motion_increments"],first,rtol=0,atol=0)
    ds.close()


from pathlib import Path

@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA unavailable or explicitly disabled")
def test_gpu_bf16_all_gradients():
    policy=DirectActionMotionPolicy(config(device="cuda")).cuda()
    with torch.autocast("cuda",dtype=torch.bfloat16): loss,_=policy(batch("cuda"))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.parameters() if p.requires_grad)


def test_baseline_observation_allowlist_and_direct_history_on_skipped_queries():
    from vision_arm.validation.adapters import Observation, MotionObservation
    from vision_arm.direct_action_motion.adapter import DirectActionMotionAdapter
    old=Observation(np.zeros((2,2,3),np.uint8),np.ones((2,2),np.uint8),np.zeros(9),"",0,0.)
    assert set(vars(old))=={"rgb","mask","state","instruction","step","sim_time"}
    adapter=DirectActionMotionAdapter();adapter.reset()
    for i in range(7):
        o=MotionObservation(old.rgb,old.mask,old.state,"",i,i*.05,
                            np.array([i*.01,0,0]),np.array([0,0,0,1.]))
        adapter.observe(o)  # Every control observation, even when executing a queued action.
    np.testing.assert_allclose(adapter.motion[:,0],.175,atol=1e-6)
    adapter.reset()
    adapter.observe(o)
    np.testing.assert_array_equal(adapter.motion,np.zeros((5,6)))


def test_checkpoint_rejects_flow_type_missing_weights_and_changed_spec(tmp_path):
    from safetensors.torch import load_file,save_file
    cfg=config();policy=DirectActionMotionPolicy(cfg)
    cp=tmp_path/"test";policy.save_pretrained(cp)
    weights=load_file(str(cp/"model.safetensors"));weights.pop(next(iter(weights)))
    save_file(weights,str(cp/"model.safetensors"))
    with pytest.raises(RuntimeError): DirectActionMotionPolicy.from_pretrained(cp)
    (cp/"motion-spec.json").write_text("{}")
    with pytest.raises(ValueError): DirectActionMotionPolicy.from_pretrained(cp)
    (cp/"config.json").write_text(json.dumps({"type":"vision_mask_flow"}))
    with pytest.raises(ValueError): DirectActionMotionConfig.from_pretrained(cp)


def test_balanced_sampler_reproducible_offsets_rank_streams_and_probabilities():
    from types import SimpleNamespace
    from vision_arm.direct_action_motion.training import MotionBalancedSampler
    class FakeDataset:
        episodes=[dict(source="static",speed_cm_s=0)]+[dict(source="dynamic",speed_cm_s=s) for s in (1,3,5)]
        ends=[10000,20000,30000,40000]
        def __len__(self): return 40000
    ds=FakeDataset()
    kwargs=dict(batch_size=8,num_replicas=2,shuffle=True,seed=42,drop_last=True)
    a=MotionBalancedSampler(ds,rank=0,**kwargs);b=MotionBalancedSampler(ds,rank=1,**kwargs)
    sequence=a.sequence()
    np.testing.assert_array_equal(sequence,a.sequence())
    assert not np.array_equal(sequence,b.sequence())
    proportions=np.bincount(sequence//10000,minlength=4)/len(sequence)
    np.testing.assert_allclose(proportions,[.5,1/6,1/6,1/6],atol=.015)
    a.start_batch=7
    assert list(a)==sequence[56:].tolist()
    a.set_epoch(1)
    assert not np.array_equal(sequence,a.sequence())


def test_closed_loop_summary_separates_errors_from_success_denominator():
    from scripts.evaluate_direct_action_motion import summarize
    rows=[dict(model="direct",group="static",scene="s",target="t",latencies=[.01,.03],
               jitter=[.1]*7,result=dict(reason="success")),
          dict(model="direct",group="static",scene="s",target="t",latencies=[],
               jitter=None,result=dict(reason="error"))]
    all_group=next(row for row in summarize(rows) if row["group"]=="all")
    assert all_group["finished"]==2 and all_group["denominator"]==1
    assert all_group["success_rate"]==1 and all_group["reasons"]["error"]==1
    assert all_group["inference_end_to_end_p50_s"]==.02
