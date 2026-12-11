"""Read-only, machine-readable episode checks with independent findings."""
from pathlib import Path
import hashlib
import json
import h5py
import numpy as np
from .schema import fields_for_version, validate_metadata, ExpertPhase
from .reader import validate_file, dataset_hash


def file_hash(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): digest.update(block)
    return digest.hexdigest()


def check_episode(path):
    path=Path(path)
    report={'report_version':'1.0','path':str(path.resolve()),'checks':[], 'mask_summary':None,
            'data_status':'corrupt','task_outcome':'unknown','classification':'data_corruption'}
    def check(name, predicate, detail=''):
        try:
            value=predicate()
            if value is False or isinstance(value,np.bool_) and not value: raise ValueError(detail or 'condition failed')
            report['checks'].append({'name':name,'status':'pass','detail':detail})
            return True
        except Exception as exc:
            report['checks'].append({'name':name,'status':'fail','detail':f'{type(exc).__name__}: {exc}'})
            return False
    try:
        report['source_sha256']=file_hash(path)
        with h5py.File(path,'r') as f:
            check('publication',lambda:path.suffix=='.h5' and bool(f.attrs.get('storage_complete',False)), 'Closed published trajectory required')
            meta=json.loads(f.attrs['metadata_json'])
            report['target']=meta.get('target_identity')
            report['termination_reason']=meta.get('termination_reason')
            report['declared_task_outcome']='success' if meta.get('custom_success') else 'failure'
            if not check('metadata',lambda:validate_metadata(meta)):
                raise ValueError('Cannot inspect datasets without valid metadata')
            check('format_version',lambda:f.attrs['format_version']==meta['format_version'])
            specs=fields_for_version(meta['format_version']);cfg=meta['config']
            names=[];f.visititems(lambda n,o:names.append(n) if isinstance(o,h5py.Dataset) else None)
            check('required_fields',lambda:set(names)==set(specs),f'missing={sorted(set(specs)-set(names))}; extra={sorted(set(names)-set(specs))}')
            n=len(f['actions/control']);report['transitions']=n;report['observations']=n+1
            check('episode_length',lambda:1<=n<=cfg['max_steps'])
            shapes=True
            for name,spec in specs.items():
                dims={'T':n,'O':n+1,'H':cfg['image_size'],'W':cfg['image_size']}
                expected=tuple(dims.get(x,x) for x in spec.shape)
                shapes=check('shape_dtype:'+name,lambda name=name,spec=spec,expected=expected:
                    f[name].shape==expected and f[name].dtype==np.dtype(spec.dtype),f'expected {spec.dtype} {expected}') and shapes
                if name in f:
                    def finite(name=name):
                        return all(np.isfinite(f[name][start:start+8]).all() for start in range(0,len(f[name]),8))
                    check('finite:'+name,finite)
            if shapes:
                actions=f['actions/control'][:];times=f['observations/sim_time'][:]
                check('action_range',lambda:np.all(np.abs(actions)<=1),'normalized [-1,1]')
                check('time_continuity',lambda:times[0]>=0 and np.allclose(np.diff(times),1/cfg['control_hz'],atol=1e-8,rtol=0))
                check('action_observation_pairing',lambda:np.array_equal(f['actions/sim_time'][:],times[:-1]))
                check('elapsed_time',lambda:np.allclose(f['observations/elapsed_time'][:],times-times[0],atol=1e-8,rtol=0))
                check('expert_phase',lambda:np.isin(f['actions/expert_phase'][:],list(ExpertPhase)).all())
                all_valid=np.ones(n+1,dtype=bool)
                summaries={}
                for prefix,camera in ([('', 'agentview'),('wrist_', 'robot0_eye_in_hand')] if meta['format_version']=='1.2.0' else [('', 'agentview')]):
                    nonempty=[];binary=True
                    for start in range(0,n+1,8):
                        chunk=f['observations/'+prefix+'mask'][start:start+8]
                        binary &= bool(np.all(chunk<=1));nonempty.extend(chunk.any(axis=(1,2)).tolist())
                    nonempty=np.asarray(nonempty);valid=f['observations/'+prefix+'mask_valid'][:];status=f['observations/'+prefix+'mask_status'][:]
                    check(prefix+'mask_binary',lambda:binary)
                    check(prefix+'mask_semantics',lambda:np.isin(status,[0,1,2]).all() and np.array_equal(valid,status!=2) and np.array_equal(nonempty,status==0))
                    check(prefix+'mask_before_actions',lambda:valid[:-1].all())
                    all_valid &= valid
                    summaries[camera]={'visible':int(np.sum(valid&nonempty)), 'valid_empty':int(np.sum(valid&~nonempty)),
                        'unavailable':int(np.sum(~valid)), 'interpretation':'valid_empty allowed: occlusion or out of view'}
                check('mask_action_safety',lambda:all_valid[:-1].all() and (not all_valid[-1])==(meta['termination_reason']=='invalid_mask'))
                report['mask_summary']=summaries['agentview']
                report['camera_mask_summaries']=summaries
                if meta['format_version']=='1.2.0':
                    check('camera_time_pairing',lambda:np.array_equal(f['observations/wrist_sim_time'][:],times))
                    check('wrist_action_pairing',lambda:np.array_equal(f['observations/wrist_sim_time'][:-1],f['actions/sim_time'][:]))
                def termination():
                    done=f['transitions/env_done'][:];success=f['evaluation/custom_success'][:];reason=meta['termination_reason']
                    return (not done[:-1].any() and not success[:-1].any() and bool(success[-1])==meta['custom_success']
                        and (reason!='time_limit' or n==cfg['max_steps']) and (reason!='env_done' or done[-1])
                        and (not done[-1] or reason in ('custom_success','time_limit','env_done')))
                check('termination',termination)
            expected=json.loads(f.attrs['dataset_sha256_json'])
            check('integrity_fields',lambda:set(expected)==set(specs))
            for name in specs:
                check('integrity:'+name,lambda name=name:dataset_hash(f[name])==expected[name])
        check('schema_and_storage',lambda:validate_file(path))
    except Exception as exc:
        check('readable_container',lambda:(_ for _ in ()).throw(exc))
    passed=all(c['status']=='pass' for c in report['checks'])
    if passed:
        report['data_status']='valid'
        report['task_outcome']=report['declared_task_outcome']
        report['classification']='valid_success' if report['task_outcome']=='success' else 'valid_task_failure'
    report['passed_checks']=sum(c['status']=='pass' for c in report['checks'])
    report['failed_checks']=sum(c['status']=='fail' for c in report['checks'])
    return report
