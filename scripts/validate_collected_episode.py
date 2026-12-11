"""Independently compare published HDF5 to per-step collection diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
from vision_arm.datasets.schema import policy_fields_for_version
from vision_arm.datasets.reader import validate_file, EpisodeReader, indexed_episodes


def audit(run):
    run=Path(run)
    result=json.loads((run/'result.json').read_text())
    path=Path(result['path'])
    report=validate_file(path)
    if report['metadata']['format_version'] == '1.2.0':
        from vision_arm.data_generation.visibility import check_file, require_visible
        require_visible(check_file(path))
    sidecar=run/'grasp-geometry.json'
    expected=report['metadata']['provenance']['source_sha256'].get('grasp-geometry.json')
    if expected is not None:
        assert hashlib.sha256(sidecar.read_bytes()).hexdigest()==expected
        geometry=json.loads(sidecar.read_text())
        assert geometry['sidecar_version']=='1.0'
        assert geometry['profile']['name']==report['metadata']['target_identity']
        assert geometry['expert_version']==report['metadata']['provenance']['versions']['expert']
    observations=[];actions=[];sequence=[]
    for line in (run/'diagnostics.jsonl').read_text().splitlines():
        record=json.loads(line);sequence.append(record['event'])
        (observations if record['event']=='observation' else actions).append(record)
    n=report['transitions']
    assert len(observations)==n+1 and len(actions)==n
    assert sequence==['observation']+['action_intent','observation']*n
    with h5py.File(path,'r') as f:
        for index,record in enumerate(observations):
            assert record['step']==index
            assert record['target']==report['metadata']['target_identity']
            assert record['generation']==observations[0]['generation']
            for name,digest in record['frame_sha256'].items():
                actual=np.ascontiguousarray(f[name][index])
                assert hashlib.sha256(actual.tobytes()).hexdigest()==digest,(index,name)
        for index,record in enumerate(actions):
            assert record['step']==index
            assert record['sim_time']==f['observations/sim_time'][index]==f['actions/sim_time'][index]
            np.testing.assert_array_equal(np.asarray(record['action'],dtype=np.float32),f['actions/control'][index])
            assert record['phase']==f['actions/expert_phase'][index]
        cfg=report['metadata']['config'];target=cfg['target'];hold=0
        if n>=cfg['settle_steps']:
            zref=observations[cfg['settle_steps']]['diagnostic_truth'][target]['position'][2]
            for i,record in enumerate(observations):
                truth=record['diagnostic_truth'][target]
                qualified=i>=cfg['settle_steps'] and truth['position'][2]-zref>=cfg['lift_height_m'] and truth['grasped']
                hold=hold+1 if qualified else 0
                assert record['evaluation']['hold_count']==hold
                assert bool(f['evaluation/custom_success'][i])==(hold>=cfg['hold_steps'])
        image_bytes=int(f['observations/rgb'].size+f['observations/mask'].size)
    dynamic_report=None
    if report['metadata']['config'].get('motion',{}).get('enabled',False):
        cfg=report['metadata']['config'];target=cfg['target']
        origin=np.array(observations[0]['diagnostic_truth'][target]['position'])
        displacements=[float(np.linalg.norm(np.array(o['diagnostic_truth'][target]['position'])[:2]-origin[:2])) for o in observations]
        for o in observations:
            assert o['motion_state'] is not None
            np.testing.assert_array_equal(o['motion_state']['target_position'],o['diagnostic_truth'][target]['position'])
        early=cfg['settle_steps']/cfg['control_hz']+cfg['motion']['start_delay_s']+.6
        tracking=[a for a in actions if a['stage']!='settle']
        for a in tracking:
            assert a['sim_time']>=early and a['tracking']['motion_observed']
        if report['metadata']['custom_success']:
            assert tracking and max(displacements)>=.003
        mask_audits=[o['independent_wrist_mask_equal'] for o in observations if o.get('independent_wrist_mask_equal') is not None]
        assert mask_audits and all(mask_audits)
        xml=(run/'model.xml').read_text()
        assert 'motion_carrier' in xml
        dynamic_report=dict(independent_mask_checks=len(mask_audits),max_target_displacement_xy_m=max(displacements),tracking_actions=len(tracking),
            model_contains_carrier=True,motion_log_records=sum(1 for _ in (run/'motion.jsonl').open()))
    with EpisodeReader(path) as reader:
        for i in range(n):
            current,action,following,done=reader.transition(i)
            assert set(current)=={k.split('/',1)[1] for k in policy_fields_for_version(reader.metadata['format_version'])}|{'instruction'}
        reader.policy_inputs(n)
    result={'dynamic_audit':dynamic_report,'path':str(path),'transitions':n,'observations':n+1,'lossless_frame_digests_checked':len(observations),
        'exact_action_pairs_checked':len(actions),'ordered_events_checked':len(sequence),
        'custom_success':report['metadata']['custom_success'],'final_hold_count':hold,
        'on_disk_bytes':path.stat().st_size,'uncompressed_image_bytes':image_bytes,
        'default_success_index_count':len(list(indexed_episodes(run))),
        'include_failure_index_count':len(list(indexed_episodes(run,include_failures=True))),
        'shapes':report['shapes'],'dtypes':report['dtypes']}
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run');p.add_argument('--output',required=True);a=p.parse_args()
    result=audit(a.run)
    with Path(a.output).open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
