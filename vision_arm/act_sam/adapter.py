"""Same observation/action normalization and closed-loop adapter as the expert."""
from vision_arm.validation.adapters import VisionMaskFlowAdapter
from .configuration import ACTSamConfig
from .modeling import ACTSamPolicy

class ACTSamAdapter(VisionMaskFlowAdapter):
    config_class=ACTSamConfig
    policy_class=ACTSamPolicy
    def load(self,config):
        config=dict(config)
        self.native_absolute_control=bool(config.pop('native_absolute_control',False))
        if 'num_steps' in config and config['num_steps'] != 1:raise ValueError('ACT uses one decoder forward')
        super().load(dict(config,num_steps=1))
        if self.native_absolute_control and self.cfg.action_representation!='absolute_world_pose':
            raise ValueError('Native absolute control requires absolute checkpoint')
    def capabilities(self):
        result=super().capabilities()
        result.update(generator='ACT CVAE',latent_inference='z=0',temporal_aggregation=False,action_frame=self.cfg.action_frame,execution_frame='base')
        if self.cfg.gripper_mask_enabled: result['inputs']=list(result['inputs'])+['gripper_mask']; result['gripper_mask_source']=self.cfg.gripper_mask_source
        if self.cfg.camera_extrinsics_in_state:
            result['inputs']=list(result['inputs'])+['T_base_cam']
        return result

    def predict(self,o,seed):
        import numpy as np
        import time
        t=self.torch
        hw=tuple(self.cfg.image_features[self.cfg.mask_camera].shape[1:])
        expected_state_dim = self.cfg.robot_state_feature.shape[0]
        if o.state.shape!=(expected_state_dim,) or not np.isfinite(o.state).all():raise ValueError(f'Expected finite state [{expected_state_dim}]')
        if o.rgb.shape!=(*hw,3) or o.rgb.dtype!=np.uint8:raise ValueError('Invalid RGB')
        if o.mask.shape!=hw or o.mask.dtype!=np.uint8 or not np.isin(o.mask,[0,1]).all():raise ValueError('Invalid aligned mask')
        if self.cfg.gripper_mask_enabled:
            gm=getattr(o,'gripper_mask',None)
            if gm is None or gm.shape!=hw or gm.dtype!=np.uint8 or not np.isin(gm,[0,1]).all(): raise ValueError('Gripper-mask ACT requires synchronized visible gripper segmentation')
        def now():
            if self.cfg.device.startswith('cuda'):t.cuda.synchronize(self.cfg.device)
            return time.perf_counter()
        start=now()
        raw_state=o.state
        if self.cfg.camera_extrinsics_in_state:
            context=getattr(self,'current_camera_context',None)
            if context is None:raise ValueError('Camera-extrinsic ACT requires current T_base_cam before prediction')
            self.chunk_anchor_R_base_cam=np.asarray(context['R_base_cam'],dtype=np.float64).copy()
            rotation=context['R_base_cam'];translation=context['t_base_cam']
            rotation6=np.concatenate((rotation[:,0],rotation[:,1])).astype(np.float32)
            raw_state=np.concatenate((o.state,translation,rotation6)).astype(np.float32)
        batch=self.pre({'observation.images.wrist':t.from_numpy(o.rgb.copy()).permute(2,0,1),
                        'observation.target_mask':t.from_numpy(o.mask[None].copy()).float(),
                        'observation.target_mask_valid':t.tensor(True),
                        **({'observation.gripper_mask':t.from_numpy(o.gripper_mask[None].copy()).float(),'observation.gripper_mask_valid':t.tensor(True)} if self.cfg.gripper_mask_enabled else {}),
                        'observation.state':t.from_numpy(raw_state.copy()).float()})
        with t.inference_mode(),t.autocast(self.cfg.device.split(':')[0],dtype=t.bfloat16,enabled=self.inference_precision=='bf16'):
            prepared_inputs=self.policy.prepare_observation(batch); image,mask,state=prepared_inputs[:3]; gripper=prepared_inputs[3] if len(prepared_inputs)>3 else None; prepared=now()
            if self.cfg.act_fusion_type=='official_joint':
                memory,valid=self.policy.model.encode_condition(image,mask,state,gripper)
                encoded=now();conditioned=encoded
            else:
                visual=self.policy.model.embed_image(image)
                visual=self.policy.model.mask_fusion(visual,mask,(8,8))*self.cfg.connector_hidden_size**.5
                encoded=now()
                memory,valid=self.policy.model.condition_encoder(visual,self.policy.model.state_proj(state),(8,8));conditioned=now()
            prediction=self.policy.model.act(memory,valid,state[:,:self.cfg.robot_state_feature.shape[0]])[0];decoded=now()
        chunk=(prediction.float()[0]*self.std+self.mean).cpu().numpy();end=now()
        return chunk,dict(preprocess=prepared-start,vision_mask=encoded-prepared,condition=conditioned-encoded,
                          action_decode=decoded-conditioned,model=decoded-prepared,postprocess=end-decoded,end_to_end=end-start)

    def set_execution_context(self, context):
        self.current_camera_context=context
        self.current_R_base_cam=None if context is None else context.get('R_base_cam')

    def executed_action(self, observation, action):
        import numpy as np
        value=np.asarray(action,dtype=np.float32).copy()
        if self.cfg.action_frame=='camera':
            rotation=getattr(self,'chunk_anchor_R_base_cam',None)
            if rotation is None:raise ValueError('Camera-frame ACT action requires a predicted chunk anchor R_base_cam')
            rotation=np.asarray(rotation,dtype=np.float64)
            if rotation.shape!=(3,3) or not np.isfinite(rotation).all() or not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-4) or np.linalg.det(rotation)<.999:
                raise ValueError('Invalid current camera-to-base rotation')
            value[:3]=rotation@value[:3];value[3:6]=rotation@value[3:6]
            return value.astype(np.float32)
        if self.cfg.action_representation == 'absolute_world_pose':
            return self.executed_absolute_action(observation,action)
        return np.clip(value,-1,1)

    def executed_absolute_action(self, observation, action):
        """Convert each absolute target using the current control-step pose."""
        if self.cfg.action_representation == 'absolute_world_pose':
            if self.native_absolute_control:
                from .absolute_actions import native_absolute_action
                self._execution_env.absolute_policy_target=action.tolist()
                return native_absolute_action(action,self._body_to_site)
            from .absolute_actions import absolute_to_delta
            pose=self._execution_env.backend.frame.proprioception
            return absolute_to_delta(pose['eef_pos'], pose['eef_quat'], action)
        import numpy as np
        return np.clip(action,-1,1)

    def verify_execution(self, env):
        if self.cfg.action_representation == 'absolute_world_pose':
            from .absolute_actions import verify_controller
            if self.native_absolute_control:
                from .absolute_actions import enable_native_absolute
                self._body_to_site=enable_native_absolute(env)
            else:verify_controller(env)
            self._execution_env=env
