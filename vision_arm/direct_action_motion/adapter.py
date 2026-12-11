"""Validation adapter: pose-only causal history updated on EVERY control observation."""
import time
from pathlib import Path
import numpy as np
import torch
from vision_arm.validation.adapters import Adapter, ACTION
from vision_arm.vision_mask_flow.processor import make_vision_mask_flow_pre_post_processors
from .modeling import DirectActionMotionConfig, DirectActionMotionPolicy
from .motion import PoseHistory
from .inference import DirectActionInference

INPUTS=["wrist_rgb","target_mask","joint_pos","gripper_qpos","eef_pos","eef_quat","sim_time"]


class DirectActionMotionAdapter(Adapter):
    def load(self,config):
        if set(config)-{"adapter","checkpoint","device","load_seed","optimized_inference"}:
            raise ValueError("Direct model has no noise/denoise/chunk overrides")
        self.optimized_inference=config.get("optimized_inference",True)
        if type(self.optimized_inference) is not bool:
            raise ValueError("optimized_inference must be bool")
        cp=Path(config["checkpoint"])
        if not (cp/"COMPLETE").is_file():
            raise ValueError("Complete direct checkpoint required")
        cfg=DirectActionMotionConfig.from_pretrained(cp)
        cfg.device=config.get("device","cuda:0")
        torch.manual_seed(config.get("load_seed",42))
        self.cfg=cfg
        self.policy=DirectActionMotionPolicy.from_pretrained(cp,config=cfg)
        stats=torch.load(cp/"normalization_stats.pt",weights_only=True,map_location="cpu")
        self.pre,_=make_vision_mask_flow_pre_post_processors(cfg,stats)
        self.mean,self.std=(stats["action"][k].to(cfg.device) for k in ("mean","std"))
        self.inference=DirectActionInference(self.policy,self.pre)
        self.reset()

    def capabilities(self):
        return dict(inputs=INPUTS,action=ACTION,empty_mask=True,chunk_size=5,
                    instruction_used=False,precision="bf16",generation="single_forward")

    def reset(self):
        self.history=PoseHistory()
        if hasattr(self,"policy"): self.policy.reset()

    def observe(self,o):
        if o.eef_pos is None or o.eef_quat is None:
            raise ValueError("Measured end-effector pose required; no action-derived fallback")
        self.motion=self.history.observe(o.eef_pos,o.eef_quat,o.sim_time)

    def predict(self,o,seed):
        if self.optimized_inference:
            return self._predict_optimized(o,seed)
        return self._predict_reference(o,seed)

    def _predict_reference(self,o,seed):
        def sync():
            if self.cfg.device.startswith("cuda"): torch.cuda.synchronize(self.cfg.device)
        sync();start=time.perf_counter()
        self.observe(o)  # Idempotent at warmup/repeated current observation.
        raw={"observation.images.wrist":torch.from_numpy(o.rgb.copy()).permute(2,0,1),
             "observation.target_mask":torch.from_numpy(o.mask[None].copy()).float(),
             "observation.target_mask_valid":torch.tensor(True),
             "observation.state":torch.from_numpy(o.state.copy()).float()}
        batch=self.pre(raw)
        batch["observation.motion_increments"]=torch.from_numpy(self.motion)[None].to(self.cfg.device)
        sync();prepared=time.perf_counter()
        with torch.inference_mode(),torch.autocast(self.cfg.device.split(":")[0],dtype=torch.bfloat16):
            prediction=self.policy.predict_action_chunk(batch)
        sync();modeled=time.perf_counter()
        chunk=(prediction[0].float()*self.std+self.mean).cpu().numpy()
        sync();end=time.perf_counter()
        return chunk,dict(preprocess=prepared-start,model=modeled-prepared,postprocess=end-modeled,
                          end_to_end=end-start)

    def _predict_optimized(self,o,seed):
        def sync():
            if self.cfg.device.startswith("cuda"): torch.cuda.synchronize(self.cfg.device)
        sync();start=time.perf_counter()
        self.observe(o)
        prepared=self.inference._prepare(o,self.motion)
        sync();ready=time.perf_counter()
        with torch.inference_mode(),torch.autocast(self.cfg.device.split(":")[0],dtype=torch.bfloat16):
            prediction=self.inference._forward(prepared)
        sync();modeled=time.perf_counter()
        chunk=(prediction[0].float()*self.std+self.mean).cpu().numpy()
        sync();end=time.perf_counter()
        return chunk,dict(preprocess=ready-start,model=modeled-ready,postprocess=end-modeled,
                          end_to_end=end-start)

    def close(self):
        if hasattr(self,"inference"): del self.inference
        if hasattr(self,"policy"): del self.policy
