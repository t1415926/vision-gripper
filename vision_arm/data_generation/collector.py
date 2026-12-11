"""One synchronous expert episode, streamed to disk without retaining images."""
from pathlib import Path
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import shutil
import traceback
import uuid
import xml.etree.ElementTree as ET
import numpy as np
from vision_arm.sim import ROOT, validate_action
from vision_arm.datasets.schema import CONTROLLER
from vision_arm.datasets.writer import EpisodeWriter, atomic_json
from .scene import GraspScene
from .experts.base import read_truth
from .experts.grasp_fsm import ExpertFailure
from .experts.registry import create, describe
from .evaluator import GraspEvaluator
from .target_mask import TargetMappingError


def json_value(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    raise TypeError(type(value).__name__)


def observation_values(obs, evaluation, start_time, version):
    values = {'observations/rgb': obs.rgb, 'observations/mask': obs.mask,
              **{'observations/'+k: v for k,v in obs.proprioception.items()},
              'observations/mask_valid': np.asarray(obs.mask_valid, dtype=bool),
              'observations/mask_status': np.asarray(obs.mask_status, dtype=np.uint8),
              'observations/sim_time': np.asarray(obs.sim_time, dtype=np.float64),
              'observations/elapsed_time': np.asarray(obs.sim_time-start_time, dtype=np.float64),
              'evaluation/custom_success': np.asarray(evaluation['custom_success'], dtype=bool),
              'evaluation/benchmark_success': np.asarray(-1 if obs.benchmark_success is None else obs.benchmark_success,
                  dtype=np.int8 if version in ('1.1.0', '1.2.0') else bool)}
    if version == '1.2.0':
        if obs.wrist is None: raise ValueError('Missing required wrist observation')
        values.update({'observations/wrist_rgb': obs.wrist.rgb,
            'observations/wrist_mask': obs.wrist.mask,
            'observations/wrist_mask_valid': np.asarray(obs.wrist.mask_valid, dtype=bool),
            'observations/wrist_mask_status': np.asarray(obs.wrist.mask_status, dtype=np.uint8),
            'observations/wrist_sim_time': np.asarray(obs.sim_time, dtype=np.float64)})
    return values


def collect_episode(config, output, *, object_count=None, fault=None, expert_name="geometry-fsm-v4", plugins=(), visibility_policy=None):
    """fault is a labelled validation injection, never silently used for collection."""
    if fault not in (None, 'after_prepare', 'after_step', 'interrupt', 'expert_failure'):
        raise ValueError('Unknown diagnostic fault')
    if config.motion.enabled and expert_name!='dynamic-geometry-fsm-v1':
        raise ValueError('Moving collection requires explicit dynamic-geometry-fsm-v1 expert')
    if config.suspension.enabled and expert_name!=('spatial-multi-expert-v2' if config.spatial is not None else 'suspended-geometry-fsm-v1'):
        raise ValueError('Suspended collection requires explicit suspended-geometry-fsm-v1')
    output = Path(output).resolve()
    if Path('/aidata/Dts') not in output.parents:
        raise ValueError('Output must be under /aidata/Dts')
    output.mkdir(parents=True, exist_ok=False)
    config = replace(config, output_dir=str(output))
    episode_id = uuid.uuid4().hex
    created = datetime.now(timezone.utc).isoformat()
    atomic_json(output/'request.json', {'episode_id': episode_id, 'config': config.to_dict(),
                'expert_name': expert_name, 'plugins': list(plugins), 'object_count': object_count, 'diagnostic_fault': fault, 'created_at_utc': created})
    writer = None
    visibility_audit=None
    visibility_failure=False
    if visibility_policy is not None:
        if not config.suspension.enabled:raise ValueError('Visibility trajectory gate requires suspension')
        from .suspended_visibility import VisibilityAudit,VisibilityPolicy
        policy=visibility_policy if isinstance(visibility_policy,VisibilityPolicy) else VisibilityPolicy(**visibility_policy)
        visibility_audit=VisibilityAudit(policy)
    try:
        source_hashes = {}
        for pattern in ('vision_arm/**/*.py', 'configs/scenes/*.bddl', 'configs/scenes/*.json', 'configs/scene_specs/*.json', 'configs/grasp*.json', 'configs/initial_visibility.json', 'scripts/generate_dataset.py'):
            for src in ROOT.glob(pattern):
                relative = src.relative_to(ROOT)
                dest = output/'source'/relative; dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
                source_hashes[str(relative)] = hashlib.sha256(src.read_bytes()).hexdigest()
        with GraspScene(config, object_count=object_count) as scene, (output/'diagnostics.jsonl').open('x') as diagnostics, ExitStack() as resources:
            obs = scene.reset()
            driver=getattr(scene.sim,'motion_driver',None)
            if driver is not None:
                motion_log=resources.enter_context((output/'motion.jsonl').open('x'))
                driver.record=lambda state: motion_log.write(json.dumps(state,allow_nan=False)+'\n')
                atomic_json(output/'motion-path.json',driver.path_info)
                from .suspension import SYNC_NOTICE as SUSPENSION_NOTICE
                atomic_json(output/'motion-mode.json',dict(collection_mode='synchronous_suspended' if config.suspension.enabled else 'synchronous_dynamic',notice=SUSPENSION_NOTICE if config.suspension.enabled else '同步动态目标测试，未模拟推理延迟期间的目标运动',gravity_assistance=config.suspension.gravity_assistance))
            # Reject invisible initial targets before constructing/calling the expert.
            if config.format_version == '1.2.0' and not config.suspension.enabled:
                from .visibility import check_observation
                visibility = check_observation(obs)
                atomic_json(output/'initial-visibility.json', visibility)
                if not visibility['pass']:
                    report = {'episode_id': episode_id, 'status': 'rejected_before_action',
                        'path': None, 'custom_success': False,
                        'termination_reason': 'initial_target_not_visible',
                        'detail': visibility, 'outcome_class': 'initial_visibility_rejected',
                        'transitions': 0, 'observations': 1}
                    atomic_json(output/'result.json', report)
                    return report
            if scene.sim.layout:
                from .layouts import split_for
                layout = scene.sim.layout
                atomic_json(output/'scene.json', {**layout, 'initial_state': config.initial_state,
                    'initial_seed': layout['initial_seeds'][config.initial_state],
                    'split': split_for(layout, config.initial_state)})
            identity = scene.target
            truth = read_truth(scene)
            initial_state = scene.sim._env.sim.get_state().flatten().astype('<f8')
            np.save(output/'initial-state.npy', initial_state)
            model_xml = scene.sim._env.sim.model.get_xml() if driver is not None else scene.sim._env.env.model.get_xml()
            (output/'model.xml').write_text(model_xml)
            state_hash = hashlib.sha256(initial_state.tobytes()).hexdigest()
            bddl = scene.sim.bddl
            bddl_hash = hashlib.sha256(bddl.read_bytes()).hexdigest()
            controller = scene.sim.validate_openpi_controller()
            live = scene.sim._env.env.robots[0].part_controllers['right']
            if controller['reference_frame'] != 'base' or live._goal_update_mode != 'achieved':
                raise ValueError('Controller differs from dataset contract')
            versions = {n: importlib.metadata.version(n) for n in ('numpy', 'scipy', 'h5py', 'robosuite', 'mujoco')}
            expert = create(expert_name, config, plugins); expert.reset(identity)
            versions['expert'] = expert.version
            metadata = dict(format_version=config.format_version, episode_id=episode_id,
                scene_group_id=hashlib.sha256(json.dumps({'bddl': bddl_hash, 'state': state_hash,
                    'seed': config.seed, 'model': hashlib.sha256(model_xml.encode()).hexdigest()}, sort_keys=True).encode()).hexdigest(),
                created_at_utc=created, config=config.to_dict(), target_identity=identity.name,
                instruction=config.instruction, benchmark_instruction=scene.sim.instruction,
                provenance={'source_sha256': source_hashes, 'bddl_sha256': bddl_hash,
                    'initial_state_sha256': state_hash,
                    'libero_commit': (ROOT/'third_party/LIBERO/.source-commit').read_text().strip(),
                    'versions': versions, 'controller': dict(CONTROLLER)},
                termination_reason='expert_failure', trajectory_status='failure', quality_errors=[],
                custom_success=False, benchmark_success=obs.benchmark_success,
                image_transform='vertical_flip_only', mask_source='sim_instance_gt')
            atomic_json(output/'identity.json', {'target': asdict(identity), 'controller': controller,
                'cameras': list(config.camera_names),
                'shared_action_sequence': 'actions/control[t] uses both camera observations at t',
                'source_revision_note': 'LIBERO archive marker, not a Git checkout; installed deployment patches retained'})
            asset_hashes={}
            for element in ET.fromstring(model_xml).iter():
                if 'file' in element.attrib:
                    path=Path(element.attrib['file'])
                    if path.is_file():asset_hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
            atomic_json(output/'grasp-geometry.json', {'sidecar_version':'1.0',**describe(expert, identity.name), 'asset_sha256':asset_hashes,'expert_version':expert.version})
            metadata['provenance']['source_sha256']['grasp-geometry.json']=hashlib.sha256((output/'grasp-geometry.json').read_bytes()).hexdigest()
            if config.suspension.enabled:
                from .suspension_evaluator import SuspensionEvaluator
                evaluator=SuspensionEvaluator(config,scene)
            else:evaluator = GraspEvaluator(config)
            evaluator.reset(identity)
            evaluation = evaluator.update(obs, truth)
            start_time = obs.sim_time
            writer = EpisodeWriter(output, config, episode_id)

            def gate_visibility(current, result, privileged):
                nonlocal visibility_failure
                if visibility_audit is not None:
                    row=visibility_audit.update(current,privileged.grasped)
                    visibility_failure |= row['required'] and not row['passed']
                    if visibility_failure:result['custom_success']=False

            def log_observation(current, result, privileged, values):
                mask_audit=None
                if driver is not None and current.step_index%20==0:
                    env=scene.sim._env.env
                    raw=env.sim.render(camera_name='robot0_eye_in_hand',width=config.image_size,height=config.image_size,depth=False,segmentation=True)
                    independent=np.isin(raw[::-1,:,1],identity.geom_ids).astype(np.uint8)
                    mask_audit=bool(np.array_equal(independent,current.wrist.mask))
                    if not mask_audit:raise RuntimeError('Independent dynamic target geometry mask mismatch')
                diagnostics.write(json.dumps({'event': 'observation', 'step': current.step_index,
                    'sim_time': current.sim_time, 'generation': current.generation, 'target': current.target_identity,
                    'frame_sha256': {n: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for n,v in values.items()},
                    'diagnostic_truth': privileged.objects, 'evaluation': result,
                    'motion_state':driver.get_state() if driver is not None else None, 'independent_wrist_mask_equal':mask_audit,
                    'environment_success': bool(scene.sim._env.check_success()),
                    'environment_success_source': 'custom BDDL predicate; original LIBERO benchmark not applicable'},
                    default=json_value, allow_nan=False)+'\n')
                diagnostics.flush()

            gate_visibility(obs,evaluation,truth)
            values = observation_values(obs, evaluation, start_time, config.format_version)
            writer.start(values); log_observation(obs, evaluation, truth, values)
            detail = None
            settle_positions=[truth.position.copy()]
            while True:
                if visibility_failure:
                    reason='visibility_rejected';detail=visibility_audit.report()['first_failure'];break
                if not obs.masks_valid:
                    reason = 'invalid_mask'; break
                try:
                    if fault == 'expert_failure' and obs.step_index == 25:
                        raise ExpertFailure('injected_expert_failure')
                    # Quantize ONCE to schema precision, execute that exact stored control.
                    action = validate_action(expert.act(obs, truth)).astype(np.float32)
                except ExpertFailure as exc:
                    detail = str(exc)
                    reason = 'time_limit' if detail == 'time_limit' else 'expert_failure'
                    break
                writer.prepare(action, int(expert.phase), obs.sim_time)
                diagnostics.write(json.dumps({'event': 'action_intent', 'step': obs.step_index,
                    'sim_time': obs.sim_time, 'action': action.tolist(), 'phase': int(expert.phase),
                    'stage': expert.stage, 'tracking':getattr(expert,'tracking_diagnostics',None), 'geometry': describe(expert, identity.name)['geometry']}, allow_nan=False)+'\n'); diagnostics.flush()
                if obs.step_index == 25 and fault in ('after_prepare', 'interrupt'):
                    if fault == 'interrupt': raise KeyboardInterrupt('injected interrupt before execution')
                    raise RuntimeError('injected failure after durable prepare')
                result = scene.step(action)
                if obs.step_index == 25 and fault == 'after_step':
                    raise RuntimeError('injected failure after physics, before observation commit')
                next_obs = result.observation
                if (next_obs.generation != identity.generation or next_obs.target_identity != identity.name
                        or next_obs.step_index != obs.step_index+1):
                    raise TargetMappingError('Episode identity/step changed during collection')
                truth = read_truth(scene)
                if driver is not None and not config.suspension.enabled and next_obs.step_index<=config.settle_steps:
                    settle_positions.append(truth.position.copy())
                    if next_obs.step_index==config.settle_steps:
                        if np.max(np.ptp(np.array(settle_positions[-5:]),axis=0))>.001 or abs(driver.get_state()['target_velocity'][2])>.005:
                            raise RuntimeError('Target not stable on carrier before dynamic height baseline')
                evaluation = evaluator.update(next_obs, truth)
                gate_visibility(next_obs,evaluation,truth)
                values = observation_values(next_obs, evaluation, start_time, config.format_version)
                writer.commit(values, result.done)
                log_observation(next_obs, evaluation, truth, values)
                obs = next_obs
                reason = ('invalid_mask' if not obs.masks_valid else
                          'time_limit' if visibility_failure and obs.step_index >= config.max_steps else
                          'env_done' if visibility_failure and result.done else
                          'visibility_rejected' if visibility_failure else 'custom_success' if evaluation['custom_success'] else
                          'time_limit' if obs.step_index >= config.max_steps else
                          'env_done' if result.done else 'invalid_mask' if not obs.masks_valid else
                          'expert_failure' if evaluation['failure_reason'] else None)
                if reason:
                    detail = visibility_audit.report()['first_failure'] if visibility_failure else evaluation['failure_reason']; break
            if visibility_audit is not None:
                atomic_json(output/'visibility-audit.json',visibility_audit.report())
            metadata.update(termination_reason=reason, custom_success=bool(evaluation['custom_success'] and not visibility_failure),
                benchmark_success=obs.benchmark_success,
                trajectory_status='success' if evaluation['custom_success'] and not visibility_failure else 'failure')
            if visibility_audit is not None:
                metadata['provenance']['source_sha256']['visibility-audit.json']=hashlib.sha256((output/'visibility-audit.json').read_bytes()).hexdigest()
            if writer.committed == 0:
                writer.abort(reason,detail or reason)
                report={'episode_id':episode_id,'status':'rejected_before_action','path':None,
                    'custom_success':False,'termination_reason':reason,'detail':detail,
                    'outcome_class':'visibility_rejected' if visibility_failure else 'expert_unsupported' if isinstance(detail,str) and detail.startswith('expert_unsupported:') else 'observation_invalid',
                    'transitions':0,'observations':1}
                atomic_json(output/'result.json',report)
                return report
            final, validation = writer.finalize(metadata)
            report = {'episode_id': episode_id, 'status': 'published', 'path': str(final),
                      'termination_reason': reason, 'detail': detail, 'custom_success': metadata['custom_success'],
                      'trajectory_status': metadata['trajectory_status'],
                      'outcome_class': ('success' if metadata['custom_success'] else 'visibility_rejected' if visibility_failure else 'expert_unsupported' if isinstance(detail,str) and detail.startswith('expert_unsupported:') else 'observation_invalid' if reason=='invalid_mask' else 'task_failure'), 'transitions': validation['transitions'],
                      'observations': validation['observations'], 'evaluation': evaluation, 'diagnostic_fault': fault}
            atomic_json(output/'result.json', report)
            atomic_json(output/'validation.json', validation)
            return report
    except BaseException as exc:
        reason = ('interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else
                  'target_config_error' if isinstance(exc, TargetMappingError) else 'simulation_error')
        detail = traceback.format_exc()
        if writer is not None and not writer.published:
            writer.abort(reason, detail)
        atomic_json(output/'error.json', {'episode_id': episode_id, 'termination_reason': reason,
            'detail': detail, 'published': bool(writer and writer.published), 'diagnostic_fault': fault})
        raise
