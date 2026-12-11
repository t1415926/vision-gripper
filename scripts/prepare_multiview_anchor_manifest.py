#!/usr/bin/env python3
"""Build an ACT manifest with chunk-anchor camera actions and explicit camera pose."""
import argparse
import copy
import json
from pathlib import Path

import h5py
import numpy as np

from vision_arm.training.wrist_data import Moments, camera_extrinsic_array, digest, state_array


def prepare(source, output, chunk_size=20):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads(source.read_text())
    provenance = manifest.get('multiview_provenance', {})
    if provenance.get('version') != 'earlyclose-eight-view-v1':
        raise ValueError('Expected the audited earlyclose eight-view v1 manifest')
    moments = {'observation.state': Moments(), 'action': Moments()}
    train_frames = 0
    target_occurrences = 0
    for number, episode in enumerate(manifest['episodes'], 1):
        path = Path(episode['path'])
        with h5py.File(path, 'r') as f:
            transitions = int(episode['transitions'])
            base = f['actions/control_base']
            rotations = f['observations/R_cam_base']
            transforms = f['observations/T_base_cam']
            if base.shape != (transitions, 7) or rotations.shape != (transitions + 1, 3, 3) \
                    or transforms.shape != (transitions + 1, 4, 4):
                raise ValueError(f'Invalid action or extrinsic shape: {path}')
            if episode['split'] != 'train':
                continue
            state = np.concatenate((state_array(f, slice(0, transitions)),
                                    camera_extrinsic_array(f, slice(0, transitions))), axis=-1)
            moments['observation.state'].add(state)
            train_frames += transitions
            for anchor in range(transitions):
                end = min(anchor + chunk_size, transitions)
                labels = np.asarray(base[anchor:end], dtype=np.float32).copy()
                rotation = np.asarray(rotations[anchor], dtype=np.float32)
                labels[:, :3] = labels[:, :3] @ rotation.T
                labels[:, 3:6] = labels[:, 3:6] @ rotation.T
                moments['action'].add(labels)
                target_occurrences += len(labels)
        if number % 1000 == 0:
            print(f'processed {number}/{len(manifest["episodes"])} episodes', flush=True)

    result = copy.deepcopy(manifest)
    result['state_fields'] = ['joint_pos', 'gripper_qpos', 'camera_translation', 'camera_rotation_6d']
    result['state_dim'] = 18
    result['state_encoding'] = 'joint_pos[7], gripper_qpos[2], T_base_cam.translation[3], R_base_cam column0[3], column1[3]'
    result['action_target'] = 'chunk_anchor_camera_v1'
    result['normalization'] = {key: moment.result() for key, moment in moments.items()}
    result['normalization_provenance'] = {
        'source_manifest': str(source),
        'source_manifest_sha256': digest(source),
        'fit_split': 'train only',
        'state_samples': train_frames,
        'action_target_occurrences': target_occurrences,
        'action_transform': 'for every chunk anchor t, rotate every valid future base delta by R_cam_base[t]',
        'split_leakage': 'none; source grouped splits preserved',
    }
    result['multiview_provenance']['version'] = 'earlyclose-eight-view-anchor-v2'
    result['multiview_provenance']['action_frame'] = 'all actions in a predicted chunk use the camera frame at the chunk anchor observation'
    result['multiview_provenance']['inverse_execution'] = 'rotate all predicted chunk translation and axis-angle vectors with current R_base_cam; retain gripper command'
    result['multiview_provenance']['normalization'] = 'recomputed from anchor-camera action occurrences and 18D state in train split only'
    result['multiview_provenance']['normalization_source'] = str(output)
    result['manifest_version'] = 2
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + '.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(output)
    print(json.dumps({'output': str(output), 'sha256': digest(output),
                      'train_frames': train_frames, 'action_target_occurrences': target_occurrences,
                      'state_mean': result['normalization']['observation.state']['mean'],
                      'state_std': result['normalization']['observation.state']['std'],
                      'action_mean': result['normalization']['action']['mean'],
                      'action_std': result['normalization']['action']['std']}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--chunk-size', type=int, default=20)
    args = parser.parse_args()
    if args.chunk_size < 1:
        raise ValueError('chunk-size must be positive')
    prepare(args.source, args.output, args.chunk_size)


if __name__ == '__main__':
    main()
