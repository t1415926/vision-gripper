from dataclasses import dataclass
from pathlib import Path
import json
from lerobot.configs import PreTrainedConfig
from vision_arm.vision_mask_flow.configuration import VisionMaskFlowConfig

@PreTrainedConfig.register_subclass('act_sam')
@dataclass
class ACTSamConfig(VisionMaskFlowConfig):
    act_fusion_type: str = "legacy_condition"
    act_native_spatial: bool = False
    act_encoder_layers: int = 4
    act_hidden_size: int = 512
    act_heads: int = 8
    act_ffn: int = 3200
    act_decoder_layers: int = 7
    act_posterior_layers: int = 4
    act_latent_dim: int = 32
    act_dropout: float = .1
    latent_kl_weight: float = 10.
    action_representation: str = "delta"
    action_frame: str = "base"
    camera_extrinsics_in_state: bool = False
    gripper_mask_enabled: bool = False
    gripper_mask_source: str = "mujoco_geom_segmentation_v1"
    state_input_enabled: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.vision_backend != 'resnet50' or (not self.act_native_spatial and self.vision_grid_size != 8) or self.condition_type != 'compact':
            raise ValueError('ACT A requires ResNet50 grid8 compact token condition')
        if self.act_native_spatial and (self.act_fusion_type != 'official_joint' or self.resnet_feature_stage != 'layer4'):
            raise ValueError('Native spatial ACT requires official_joint and full layer4')
        expected_state_dim = 18 if self.camera_extrinsics_in_state else 9
        if self.robot_state_feature.shape != (expected_state_dim,) or self.action_feature.shape != (7,):
            raise ValueError(f'ACT expects state{expected_state_dim}/action7')
        if type(self.state_input_enabled) is not bool:
            raise ValueError('state_input_enabled must be bool')
        if self.chunk_size not in (20, 50) or self.n_action_steps != 5:
            raise ValueError('ACT supports chunk20 or chunk50 with execute5')
        if self.action_frame not in ('base','camera'):
            raise ValueError('Unknown action_frame')
        if self.action_representation not in ('delta','absolute_world_pose'):
            raise ValueError('Unknown ACT action representation')
        if self.act_fusion_type not in ("legacy_condition", "official_joint"):
            raise ValueError("Unknown ACT fusion path")
        if self.gripper_mask_enabled and (self.act_fusion_type != "official_joint" or not self.act_native_spatial):
            raise ValueError("Gripper mask input requires official_joint ACT")
        if self.act_fusion_type == "official_joint" and self.act_hidden_size % 4:
            raise ValueError("Official 2D sine position width must divide four")
        for key in ('act_encoder_layers','act_hidden_size','act_heads','act_ffn','act_decoder_layers','act_posterior_layers','act_latent_dim'):
            if type(getattr(self,key)) is not int or getattr(self,key)<=0:raise ValueError(key)
        if self.act_hidden_size % self.act_heads or self.act_hidden_size % 2:
            raise ValueError('ACT width must divide heads and two')
        if not 0 <= self.act_dropout < 1 or not 0 <= self.latent_kl_weight < float('inf'):
            raise ValueError('Invalid ACT regularization')

    @property
    def spatial_grid_hw(self):
        if self.act_native_spatial:
            return tuple((n + 31) // 32 for n in self.resize_imgs_with_padding)
        return (self.vision_grid_size, self.vision_grid_size)

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        if json.loads((Path(path)/'config.json').read_text()).get('type') != 'act_sam':
            raise ValueError('ACT loading requires an ACT checkpoint')
        # Skip Flow-specific type guard, retaining LeRobot dataclass parsing.
        return super(VisionMaskFlowConfig, cls).from_pretrained(path, local_files_only=True)
