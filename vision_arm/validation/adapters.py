"""Policy boundary: observations contain no target identity or evaluator truth."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import time
import numpy as np

ACTION = dict(type='OSC_POSE', input_type='delta', reference_frame='base',
              translation_scale_m=.05, rotation_scale_rad=.5, gripper_open=-1, gripper_close=1)

@dataclass
class Observation:
    rgb: np.ndarray
    mask: np.ndarray
    state: np.ndarray
    instruction: str
    step: int
    sim_time: float
    gripper_mask: np.ndarray = None

@dataclass
class MotionObservation(Observation):
    eef_pos: np.ndarray = None
    eef_quat: np.ndarray = None


class Adapter(ABC):
    @abstractmethod
    def load(self, config): pass
    @abstractmethod
    def capabilities(self): pass
    @abstractmethod
    def reset(self): pass
    @abstractmethod
    def predict(self, observation, seed): pass
    def set_execution_context(self, context): pass
    def executed_action(self, observation, action): return np.asarray(action,dtype=np.float32)
    @abstractmethod
    def close(self): pass

class MockAdapter(Adapter):
    def load(self, config):
        if set(config)-{'adapter','chunk_size'}: raise ValueError('Unsupported mock model parameters')
        self.config = config
    def capabilities(self):
        return dict(inputs=['wrist_rgb', 'target_mask', 'joint_pos', 'gripper_qpos', 'instruction'],
                    action=ACTION, empty_mask=True, chunk_size=self.config.get('chunk_size', 3))
    def reset(self): pass
    def predict(self, observation, seed):
        start = time.perf_counter()
        a = np.zeros((self.capabilities()['chunk_size'], 7), np.float32)
        a[:, 6] = -1
        return a, dict(end_to_end=time.perf_counter()-start)
    def close(self): pass

class MaskSmolVLAAdapter(Adapter):
    def load(self, config):
        if set(config)-{'adapter','checkpoint','chunk_size','num_steps','device','load_seed'}:
            raise ValueError('Unsupported MaskSmolVLA model parameters')
        from pathlib import Path
        import torch
        from vision_arm.smolvla.configuration_mask_smolvla import MaskSmolVLAConfig
        from vision_arm.smolvla.modeling_mask_smolvla import MaskSmolVLAPolicy
        from vision_arm.smolvla.processor_mask_smolvla import make_mask_smolvla_pre_post_processors
        cp = Path(config['checkpoint']).resolve()
        if not (cp/'COMPLETE').is_file(): raise ValueError('Incomplete checkpoint')
        cfg = MaskSmolVLAConfig.from_pretrained(cp)
        if cfg.mask_camera != 'observation.images.wrist': raise ValueError('Expected wrist-only model')
        for key in ('chunk_size', 'num_steps'):
            if key in config: setattr(cfg, key, config[key])
            if type(getattr(cfg,key)) is not int or getattr(cfg, key) < 1: raise ValueError(f'Invalid {key}')
        cfg.n_action_steps = min(cfg.n_action_steps, cfg.chunk_size)
        cfg.device = config.get('device', 'cuda:0')
        self.torch, self.cfg = torch, cfg
        import json
        manifest = json.loads((cp.parent.parent/'manifest.json').read_text())
        if any(manifest.get('controller',{}).get(k)!=v for k,v in ACTION.items()) or manifest.get('controller',{}).get('rotation_representation')!='axis_angle_vector' or manifest.get('state_fields') != ['joint_pos','gripper_qpos'] or manifest.get('camera') != 'observation.images.wrist': raise ValueError('Checkpoint input/action contract incompatible')
        self.instructions = {e['instruction'] for e in manifest['episodes']}
        if len(self.instructions) != 1: raise ValueError('Current adapter requires one generic training instruction')
        torch.manual_seed(config.get('load_seed', 42))
        self.policy = MaskSmolVLAPolicy.from_pretrained(cp, config=cfg).to(cfg.device).eval()
        stats = torch.load(cp/'normalization_stats.pt', weights_only=True, map_location='cpu')
        self.pre, _ = make_mask_smolvla_pre_post_processors(cfg, stats)
        self.mean, self.std = (stats['action'][k].to(cfg.device) for k in ('mean','std'))
    def capabilities(self):
        return dict(inputs=['wrist_rgb', 'target_mask', 'joint_pos', 'gripper_qpos', 'instruction'],
                    action=ACTION, empty_mask=self.cfg.allow_empty_valid_mask,
                    chunk_size=self.cfg.chunk_size, num_steps=self.cfg.num_steps, precision='bf16')
    def reset(self): self.policy.reset()
    def predict(self, o, seed):
        from torch.utils.data import default_collate
        if o.state.shape != (9,) or not np.isfinite(o.state).all(): raise ValueError('Expected finite state [9]')
        if list(o.rgb.shape[:2]) != list(self.cfg.image_features[self.cfg.mask_camera].shape[1:]): raise ValueError('Image dimensions differ from checkpoint')
        if o.instruction not in self.instructions: raise ValueError('Instruction differs from training generic instruction')
        t = self.torch
        def sync():
            if self.cfg.device.startswith('cuda'): t.cuda.synchronize(self.cfg.device)
        sync(); start = time.perf_counter()
        inputs = {'observation.images.wrist':t.from_numpy(o.rgb.copy()).permute(2,0,1),
                  'observation.target_mask':t.from_numpy(o.mask[None].copy()).float(),
                  'observation.target_mask_valid':t.tensor(True),
                  'observation.state':t.from_numpy(o.state.copy()).float(), 'task':o.instruction}
        batch = self.pre(default_collate([inputs]))
        noise = t.randn((1,self.cfg.chunk_size,self.cfg.max_action_dim), generator=t.Generator().manual_seed(seed)).to(self.cfg.device)
        sync(); prepared = time.perf_counter()
        with t.inference_mode(), t.autocast(self.cfg.device.split(':')[0], dtype=t.bfloat16):
            prediction = self.policy.predict_action_chunk(batch, noise=noise)
        sync(); modeled = time.perf_counter()
        chunk = (prediction.float()[0]*self.std+self.mean).cpu().numpy()
        sync(); end = time.perf_counter()
        return chunk, dict(preprocess=prepared-start, model=modeled-prepared,
                           postprocess=end-modeled, end_to_end=end-start)
    def close(self):
        if hasattr(self, 'policy'): del self.policy
        if hasattr(self, 'torch') and self.torch.cuda.is_available(): self.torch.cuda.empty_cache()

class VisionMaskFlowAdapter(Adapter):
    """Self-contained vision-only flow policy; the instruction is not a model input."""
    def load(self, config):
        if set(config)-{'adapter','checkpoint','chunk_size','num_steps','device','load_seed'}:
            raise ValueError('Unsupported VisionMaskFlow model parameters')
        from pathlib import Path
        import json
        import torch
        from vision_arm.vision_mask_flow.configuration import VisionMaskFlowConfig
        from vision_arm.vision_mask_flow.modeling import VisionMaskFlowPolicy
        from vision_arm.vision_mask_flow.processor import make_vision_mask_flow_pre_post_processors
        VisionMaskFlowConfig = getattr(self, 'config_class', VisionMaskFlowConfig)
        VisionMaskFlowPolicy = getattr(self, 'policy_class', VisionMaskFlowPolicy)
        cp=Path(config['checkpoint']).resolve()
        if not (cp/'COMPLETE').is_file(): raise ValueError('Incomplete checkpoint')
        cfg=VisionMaskFlowConfig.from_pretrained(cp)
        cfg.validate_features()
        expected_state_dim=18 if getattr(cfg,'camera_extrinsics_in_state',False) else 9
        if cfg.mask_camera!='observation.images.wrist' or cfg.robot_state_feature.shape!=(expected_state_dim,) or cfg.action_feature.shape!=(7,):
            raise ValueError('Checkpoint vision/state/action features incompatible')
        if 'chunk_size' in config and config['chunk_size'] != cfg.chunk_size:
            raise ValueError('chunk_size must match the strict VisionMaskFlow checkpoint')
        inference_steps = config.get('num_steps', cfg.num_steps)
        if type(inference_steps) is not int or inference_steps < 1:
            raise ValueError('num_steps must be a positive integer')
        checkpoint_steps = cfg.num_steps
        cfg.device=config.get('device','cuda:0')
        manifest=json.loads((cp.parent.parent/'manifest.json').read_text())
        expected_fields=['joint_pos','gripper_qpos','camera_translation','camera_rotation_6d'] if expected_state_dim==18 else ['joint_pos','gripper_qpos']
        if (manifest.get('camera')!=cfg.mask_camera or manifest.get('state_fields')!=expected_fields
                or manifest.get('state_dim')!=expected_state_dim or manifest.get('action_dim')!=7
                or tuple(manifest.get('image_hw',()))!=tuple(cfg.image_features[cfg.mask_camera].shape[1:])
                or manifest.get('control_hz')!=20 or manifest.get('image_transform')!='vertical_flip_only'
                or any(manifest.get('controller',{}).get(k)!=v for k,v in ACTION.items())
                or manifest.get('controller',{}).get('rotation_representation')!='axis_angle_vector'):
            raise ValueError('Checkpoint input/action contract incompatible')
        self.inference_precision='bf16'
        metadata=cp/'rl-finetune.json'
        if metadata.exists():
            self.inference_precision=json.loads(metadata.read_text()).get('flow_precision','bf16')
            if self.inference_precision not in ('fp32','bf16'):raise ValueError('Unsupported saved flow precision')
        self.torch,self.cfg=torch,cfg
        torch.manual_seed(config.get('load_seed',42))
        self.policy=VisionMaskFlowPolicy.from_pretrained(cp,config=cfg)
        # Override sampling only after strict checkpoint loading.
        self.checkpoint_num_steps = checkpoint_steps
        self.cfg.num_steps = self.policy.config.num_steps = self.policy.model.config.num_steps = inference_steps
        stats=torch.load(cp/'normalization_stats.pt',weights_only=True,map_location='cpu')
        self.pre,_=make_vision_mask_flow_pre_post_processors(cfg,stats)
        self.mean,self.std=(stats['action'][k].to(cfg.device) for k in ('mean','std'))

    def capabilities(self):
        return dict(inputs=['wrist_rgb','target_mask','joint_pos','gripper_qpos'], action=ACTION,
                    empty_mask=self.cfg.allow_empty_valid_mask, chunk_size=self.cfg.chunk_size,
                    num_steps=self.cfg.num_steps, condition_type=self.cfg.condition_type, precision='bf16',
                    instruction_used=False)

    def reset(self): self.policy.reset()

    def predict(self,o,seed):
        t=self.torch
        if o.state.shape!=(9,) or not np.isfinite(o.state).all(): raise ValueError('Expected finite state [9]')
        image_hw=tuple(self.cfg.image_features[self.cfg.mask_camera].shape[1:])
        if tuple(o.rgb.shape)!=(*image_hw,3) or o.rgb.dtype!=np.uint8:
            raise ValueError(f'Expected uint8 wrist RGB {image_hw}')
        if o.mask.shape!=o.rgb.shape[:2] or o.mask.dtype!=np.uint8 or not np.isin(o.mask,[0,1]).all():
            raise ValueError('Expected aligned binary target mask')
        def sync():
            if self.cfg.device.startswith('cuda'): t.cuda.synchronize(self.cfg.device)
        sync();start=time.perf_counter()
        raw={'observation.images.wrist':t.from_numpy(o.rgb.copy()).permute(2,0,1),
             'observation.target_mask':t.from_numpy(o.mask[None].copy()).float(),
             'observation.target_mask_valid':t.tensor(True),
             'observation.state':t.from_numpy(o.state.copy()).float()}
        batch=self.pre(raw)
        noise=t.randn((1,self.cfg.chunk_size,self.cfg.max_action_dim),
                      generator=t.Generator().manual_seed(seed)).to(self.cfg.device)
        sync();prepared=time.perf_counter()
        with t.inference_mode(),t.autocast(self.cfg.device.split(':')[0],dtype=t.bfloat16,enabled=self.inference_precision=='bf16'):
            prediction=self.policy.predict_action_chunk(batch,noise=noise)
        sync();modeled=time.perf_counter()
        chunk=(prediction.float()[0]*self.std+self.mean).cpu().numpy()
        sync();end=time.perf_counter()
        return chunk,dict(preprocess=prepared-start,model=modeled-prepared,
                          postprocess=end-modeled,end_to_end=end-start)

    def close(self):
        if hasattr(self,'policy'): del self.policy
        if hasattr(self,'torch') and self.torch.cuda.is_available(): self.torch.cuda.empty_cache()

REGISTRY = {'mock': MockAdapter, 'mask_smolvla': MaskSmolVLAAdapter,
            'vision_mask_flow': VisionMaskFlowAdapter}

def register_adapter(name, factory):
    if name in REGISTRY: raise ValueError('Adapter already registered')
    REGISTRY[name] = factory


def make_direct_action_motion_adapter():
    from vision_arm.direct_action_motion.adapter import DirectActionMotionAdapter
    return DirectActionMotionAdapter()

REGISTRY['direct_action_motion'] = make_direct_action_motion_adapter


def make_act_sam_adapter():
    from vision_arm.act_sam.adapter import ACTSamAdapter
    return ACTSamAdapter()

REGISTRY['act_sam'] = make_act_sam_adapter
