"""Shared-trainer hook: new initialization, unchanged grouped data and action statistics."""
import bisect
import json
from pathlib import Path
import torch
from lerobot.configs import FeatureType, PolicyFeature
from vision_arm.training.wrist_data import WristDataset, CAMERA
from vision_arm.vision_mask_flow.processor import make_vision_mask_flow_pre_post_processors
from .motion import estimate_velocity, motion_increments, MOTION_SPEC
from .modeling import DirectActionMotionConfig, DirectActionMotionPolicy


class MotionWristDataset(WristDataset):
    def __init__(self,manifest,split,horizon,max_open_files=8):
        if horizon != 5 or manifest["control_hz"] != 20:
            raise ValueError("Motion experiment requires five actions at 20Hz")
        super().__init__(manifest,split,horizon,max_open_files)

    def __getitem__(self,index):
        sample=super().__getitem__(index)
        ep=bisect.bisect_right(self.ends,index)
        t=index-(self.ends[ep-1] if ep else 0)
        f=self._file(self.episodes[ep])
        # Slice ends at t+1 (exclusive): no future observation, action, object or success access.
        history=slice(max(0,t-3),t+1)
        velocity=estimate_velocity(f["observations/eef_pos"][history],
                 f["observations/eef_quat"][history],f["observations/sim_time"][history])
        sample["observation.motion_increments"]=torch.from_numpy(motion_increments(velocity))
        return sample


class MotionPreprocessor:
    def __init__(self,base,device):
        self.base,self.device=base,device

    def __call__(self,raw):
        motion=raw["observation.motion_increments"].to(self.device,dtype=torch.float32)
        batch=self.base(raw)
        batch["observation.motion_increments"]=motion  # Never state/action-normalize physical twist.
        return batch

    def save_pretrained(self,*args,**kwargs):
        return self.base.save_pretrained(*args,**kwargs)


def build_direct_policy(args,manifest,device):
    if args.resume or args.teacher_checkpoint or args.base_checkpoint:
        raise ValueError("Direct experiment is new initialization; no resume or teacher migration")
    if manifest["control_hz"]!=20 or manifest["controller"]["reference_frame"]!="base":
        raise ValueError("Unsupported motion timing/frame")
    cfg=DirectActionMotionConfig(device=str(device),push_to_hub=False,
        resnet_pretrained=True,resnet_freeze=False,
        expert_config=dict(hidden_size=32,intermediate_size=64,num_hidden_layers=2,
             num_attention_heads=4,num_key_value_heads=2,head_dim=8),
        input_features={CAMERA:PolicyFeature(FeatureType.VISUAL,(3,*manifest["image_hw"])),
                        "observation.state":PolicyFeature(FeatureType.STATE,(9,))},
        output_features={"action":PolicyFeature(FeatureType.ACTION,(7,))},
        provenance=dict(initialization="NEW ImageNet ResNet-50 + randomly initialized fusion/state/condition/action head; no baseline or teacher weights",
                        motion=MOTION_SPEC,training_sampling='mixed baseline Philox([seed,epoch,rank]); static .5, dynamic1/3/5 each 1/6; replacement uniform within frame group'))
    policy=DirectActionMotionPolicy(cfg).to(device)
    stats={k:{field:torch.tensor(v[field],dtype=torch.float32) for field in ("mean","std")}
           for k,v in manifest["normalization"].items()}
    pre,post=make_vision_mask_flow_pre_post_processors(cfg,stats)
    return policy,MotionPreprocessor(pre,device),post,stats


class MotionBalancedSampler(torch.utils.data.DistributedSampler):
    """Same Philox frame sampling as the mixed baseline: .5, 1/6, 1/6, 1/6."""
    def __init__(self,dataset,*,batch_size,**kwargs):
        import numpy as np
        super().__init__(dataset,**kwargs)
        self.batch_size,self.start_batch=batch_size,0
        pools=[[] for _ in range(4)];start=0
        for e,end in zip(dataset.episodes,dataset.ends):
            group=0 if e["source"]=="static" else {1:1,3:2,5:3}[e["speed_cm_s"]]
            pools[group].append(np.arange(start,end,dtype=np.int64));start=end
        if not all(pools): raise ValueError("Balanced motion training requires static and 1/3/5cm/s groups")
        self.pools=[np.concatenate(p) for p in pools]

    def sequence(self):
        import numpy as np
        rng=np.random.Generator(np.random.Philox(np.random.SeedSequence([self.seed,self.epoch,self.rank])))
        groups=rng.choice(4,self.num_samples,p=[.5,1/6,1/6,1/6])
        indices=np.empty(self.num_samples,dtype=np.int64)
        for group,pool in enumerate(self.pools):
            mask=groups==group
            indices[mask]=pool[rng.integers(0,len(pool),size=int(mask.sum()))]
        return indices

    def __iter__(self):
        return iter(self.sequence()[self.start_batch*self.batch_size:].tolist())
