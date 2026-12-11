"""Reuse audited original SFT initialization; retain only condition modules."""
import dataclasses,json,os,copy
from pathlib import Path
from vision_arm.vision_mask_flow.training import build_student_policy
from vision_arm.vision_mask_flow.processor import make_vision_mask_flow_pre_post_processors
from .configuration import ACTSamConfig
from .modeling import ACTSamPolicy,ResNet18SpatialEncoder,NativeResNetSpatialEncoder
from vision_arm.vision_mask_flow.configuration import FeatureType,PolicyFeature
import torch
from safetensors.torch import load_file

CONDITION_MODULES=('resnet_encoder','mask_fusion','state_proj','condition_encoder')

def build_act_policy(args,manifest,device):
    if args.act_init_checkpoint and not args.resume:
        source=Path(args.act_init_checkpoint)
        if not (source/'COMPLETE').is_file():raise ValueError('ACT initialization must be a complete checkpoint')
        base=ACTSamConfig.from_pretrained(source)
        if base.action_representation!='delta' or base.act_fusion_type!='official_joint' or base.resnet_variant!='resnet18' or base.chunk_size!=args.chunk_size or base.latent_kl_weight!=args.latent_kl_weight:
            raise ValueError('ACT warm-start architecture/loss differs from requested experiment')
        if tuple(base.image_features[base.mask_camera].shape[1:])!=tuple(manifest['image_hw']):raise ValueError('ACT warm-start raw image dimensions differ')
        values={f.name:getattr(base,f.name) for f in dataclasses.fields(base) if f.init}
        is_camera_anchor = manifest.get('action_target') == 'chunk_anchor_camera_v1' and manifest.get('state_dim') == 18
        if not is_camera_anchor and manifest.get('state_dim') != 9:
            raise ValueError('Expected either anchor-camera state18 or legacy state9 manifest')
        input_features=dict(values['input_features'])
        state_dim = 18 if is_camera_anchor else 9
        input_features['observation.state']=PolicyFeature(FeatureType.STATE,(state_dim,))
        values['input_features']=input_features
        values.update(action_frame='camera' if is_camera_anchor else 'base',
                      camera_extrinsics_in_state=is_camera_anchor,
                      state_input_enabled=not getattr(args,'act_no_state',False),
                      max_state_dim=max(base.max_state_dim,state_dim),device=str(device),
                      provenance=dict(base.provenance,multiview_warm_start=dict(
                          checkpoint=str(source.resolve()),optimizer='fresh',step=0,
                          action_frame='current_observation_camera',
                          normalization='recomputed from transformed train split')))
        values.update(gripper_mask_enabled=bool(getattr(args,'act_gripper_mask',False)))
        cfg=ACTSamConfig(**values);policy=ACTSamPolicy(cfg)
        weights=load_file(str(source/'model.safetensors'),device='cpu')
        initialized=policy.state_dict()
        adapted=[]
        for key,value in weights.items():
            if getattr(args,'act_no_state',False) and key in ('model.act.proprio_projection.weight','model.act.proprio_projection.bias','model.act.posterior_state.weight', 'model.act.posterior_state.bias','model.act.additional_position.weight','model.act.posterior_position'):
                continue
            if key not in initialized:
                raise ValueError(f'Unexpected warm-start weight: {key}')
            target=initialized[key]
            if value.shape == target.shape:
                initialized[key]=value
            elif key in ('model.act.proprio_projection.weight','model.act.posterior_state.weight') \
                    and value.ndim == 2 and target.ndim == 2 and value.shape[0] == target.shape[0] \
                    and value.shape[1] == 9 and target.shape[1] == 18:
                target.zero_();target[:,:9]=value;adapted.append(key)
            else:
                raise ValueError(f'Incompatible warm-start weight {key}: {tuple(value.shape)} -> {tuple(target.shape)}')
        policy.load_state_dict(initialized,strict=True)
        if not getattr(args,'act_no_state',False):
            state_keys=('model.act.proprio_projection.weight','model.act.posterior_state.weight')
            if any(key not in weights for key in state_keys) or len(adapted) not in (0,2):
                raise ValueError(f'Expected both ACT state projections to load unchanged or expand together, adapted={adapted}')
        stats={k:{f:torch.tensor(v[f],dtype=torch.float32) for f in ('mean','std')} for k,v in manifest['normalization'].items()}
        pre,post=make_vision_mask_flow_pre_post_processors(cfg,stats);cfg.device=str(device);policy.to(device)
    elif args.resume:
        cfg=ACTSamConfig.from_pretrained(args.resume);cfg.device=str(device)
        if bool(getattr(args,'act_gripper_mask',False)) != cfg.gripper_mask_enabled:raise ValueError('Resume gripper-mask architecture differs')
        for k in ('resnet_variant','resnet_feature_stage','vision_backend','vision_grid_size','resnet_pretrained','resnet_freeze','vision_input_normalization'):
            if getattr(args,k,None) is not None and getattr(args,k)!=getattr(cfg,k):raise ValueError('Resume mismatch: '+k)
        if getattr(args,'act_native_spatial',False) and (not cfg.act_native_spatial or tuple(args.act_image_size)!=tuple(cfg.resize_imgs_with_padding)):raise ValueError('Resume native geometry mismatch')
        if getattr(args,'act_fusion_type',None) not in (None,cfg.act_fusion_type):raise ValueError('Resume fusion path differs')
        policy=ACTSamPolicy.from_pretrained(args.resume,config=cfg)
        stats=torch.load(Path(args.resume)/'normalization_stats.pt',weights_only=True,map_location='cpu')
        for k in ('action','observation.state'):
            for f in ('mean','std'):
                if not torch.equal(stats[k][f],torch.tensor(manifest['normalization'][k][f])):raise ValueError('Normalization changed')
        pre,post=make_vision_mask_flow_pre_post_processors(cfg,stats)
    else:
        is_camera_anchor = (manifest.get('action_target') == 'chunk_anchor_camera_v1'
                            and manifest.get('state_dim') == 18)
        if is_camera_anchor:
            # Initialize the ACT architecture from scratch. The SAM teacher is used only as
            # the documented target-mask encoder initializer; no prior ACT weights are read.
            from vision_arm.vision_mask_flow.modeling import VisionMaskFlowPolicy
            teacher = VisionMaskFlowPolicy.from_teacher_checkpoint(
                args.teacher_checkpoint, device='cpu', vision_backend='resnet50',
                resnet_variant='resnet50', resnet_feature_stage='layer3',
                vision_grid_size=8, resnet_pretrained=False, resnet_freeze=False,
                vision_input_normalization='imagenet')
            values = {f.name: getattr(teacher.config, f.name)
                      for f in dataclasses.fields(teacher.config) if f.init}
            from vision_arm.vision_mask_flow.configuration import FeatureType, PolicyFeature
            input_features = dict(values['input_features'])
            input_features['observation.state'] = PolicyFeature(FeatureType.STATE, (18,))
            values['input_features'] = input_features
            values.update(
                act_fusion_type='official_joint', act_native_spatial=True,
                resize_imgs_with_padding=tuple(args.act_image_size),
                resnet_variant=args.resnet_variant or 'resnet18',
                resnet_feature_stage=args.resnet_feature_stage or 'layer4',
                resnet_pretrained=True if args.resnet_pretrained is None else args.resnet_pretrained,
                resnet_freeze=False if args.resnet_freeze is None else args.resnet_freeze,
                vision_input_normalization=args.vision_input_normalization or 'imagenet',
                vision_grid_size=args.vision_grid_size or 8,
                chunk_size=args.chunk_size, n_action_steps=args.n_action_steps,
                camera_extrinsics_in_state=True, action_frame='camera',
                state_input_enabled=not getattr(args, 'act_no_state', False),
                gripper_mask_enabled=bool(getattr(args, 'act_gripper_mask', False)),
                max_state_dim=max(values['max_state_dim'], 18), device=str(device),
                provenance=dict(teacher.config.provenance, training_initialization={
                    'mode': 'fresh_act_from_scratch',
                    'act_weights': 'random initialization; no previous ACT checkpoint weights loaded',
                    'resnet18': 'ImageNet pretrained weights',
                    'target_mask_encoder': 'copied from original sam_dense teacher initialization',
                    'gripper_mask_encoder': 'independent random initialization',
                    'action_frame': 'chunk_anchor_camera_v1'}))
            cfg = ACTSamConfig(**values)
            policy = ACTSamPolicy(cfg)
            # Copy only the original target-mask encoder; all ACT/head and gripper modules stay fresh.
            policy.model.mask_fusion = teacher.model.mask_fusion
            policy.model.resnet_encoder = NativeResNetSpatialEncoder(
                cfg, pretrained=cfg.resnet_pretrained)
            del teacher
            stats = {k: {f: torch.tensor(v[f], dtype=torch.float32)
                         for f in ('mean', 'std')}
                     for k, v in manifest['normalization'].items()}
            pre, post = make_vision_mask_flow_pre_post_processors(cfg, stats)
            cfg.device = str(device)
            policy.to(device)
        else:
            # This original conversion audits every teacher key, ImageNet source and normalization.
            # Its temporary Flow action modules are discarded, never used for ACT prediction.
            teacher_args=copy.copy(args)
            requested_native=getattr(args,'act_native_spatial',False)
            requested_r18=getattr(args,'resnet_variant',None)=='resnet18'
            if requested_r18 or requested_native:
                if getattr(args,'act_fusion_type',None)!='official_joint':raise ValueError('ResNet18 requires official joint ACT')
                teacher_args.resnet_variant='resnet50';teacher_args.resnet_feature_stage='layer3'
            flow,pre,post,stats=build_student_policy(teacher_args,manifest,'cpu')
            values={f.name:getattr(flow.config,f.name) for f in dataclasses.fields(flow.config) if f.init}
            if requested_r18:values.update(resnet_variant='resnet18',resnet_feature_stage='layer4')
            if requested_native:values.update(resnet_variant=args.resnet_variant,resnet_feature_stage='layer4',resize_imgs_with_padding=tuple(args.act_image_size),act_native_spatial=True)
            values.update(chunk_size=args.chunk_size,n_action_steps=args.n_action_steps,
                          state_input_enabled=not getattr(args,'act_no_state',False))
            values.update(gripper_mask_enabled=bool(getattr(args,'act_gripper_mask',False)))
            cfg=ACTSamConfig(**values,act_fusion_type=getattr(args,'act_fusion_type',None) or 'legacy_condition');policy=ACTSamPolicy(cfg)
            retained=CONDITION_MODULES if cfg.act_fusion_type=='legacy_condition' else ('resnet_encoder','mask_fusion')
            if requested_r18 or requested_native:retained=('mask_fusion',)
            for name in retained:setattr(policy.model,name,getattr(flow.model,name))
            if requested_native:policy.model.resnet_encoder=NativeResNetSpatialEncoder(cfg,pretrained=cfg.resnet_pretrained)
            elif requested_r18:policy.model.resnet_encoder=ResNet18SpatialEncoder(cfg,pretrained=cfg.resnet_pretrained)
            del flow
            cfg.device=str(device);policy.to(device)
            pre,post=make_vision_mask_flow_pre_post_processors(cfg,stats)
            cfg.provenance=dict(cfg.provenance,act_reference=dict(url='https://github.com/tonyzhaozh/act',commit='742c753c0d4a5d87076c8f69e5628c79a8cc5488',license='MIT'),retained_modules=list(retained),act_fusion_type=cfg.act_fusion_type,act_encoder_layers=cfg.act_encoder_layers,mask_fusion='existing960dim SAM prompt before shared Linear960to512; no sqrt960 scaling in official_joint',joint_transformer='official ACT 4enc/7dec positional attention; state9/action7',actual_backbone=dict(variant=cfg.resnet_variant,stage=cfg.resnet_feature_stage,initialization=policy.model.resnet_encoder.initialization_info),teacher_conversion_note='temporary R50 Flow constructor audits teacher normalization and Mask; its unused modules are discarded',act_initialization='Xavier uniform matrices; PyTorch default vector/bias initialization; fresh optimizer/step0',discarded_flow_modules=['prefix_adapters','action_expert','action_in_proj','action_out_proj','action_time_mlp_in','action_time_mlp_out'])
            if int(os.environ.get('RANK','0'))==0:
                (Path(args.output)/'migration_report.json').write_text(json.dumps(cfg.provenance,indent=2)+'\n')
    if int(os.environ.get('RANK','0'))==0:
        counts={n:sum(p.numel() for p in m.parameters()) for n,m in policy.model.named_children()}
        counts['act_detail']={n:sum(p.numel() for p in m.parameters()) for n,m in policy.model.act.named_children()}
        counts['total']=sum(p.numel() for p in policy.parameters())
        (Path(args.output)/'parameter-counts.json').write_text(json.dumps(counts,indent=2)+'\n')
    return policy,pre,post,stats
