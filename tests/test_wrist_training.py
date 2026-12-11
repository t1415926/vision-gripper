import json
import os
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import pytest
import torch

from vision_arm.training.wrist_data import CAMERA, CONTROLLER, WristDataset, prepare_manifest


def collection(root):
    records = []
    for state in range(4):
        for target in range(2):
            name = f'episode-{state}-{target}'
            path = root / (name + '.h5')
            t = 3 + target
            cfg = dict(task_name='scene-A', initial_state=state, control_hz=20)
            meta = dict(config=cfg, episode_id=name, trajectory_status='success', quality_errors=[],
                        format_version='1.2.0', image_transform='vertical_flip_only',
                        provenance={'controller': CONTROLLER}, instruction='Grasp the masked object.')
            with h5py.File(path, 'w') as f:
                f.attrs['metadata_json'] = json.dumps(meta)
                f.attrs['storage_complete'] = True
                f['observations/wrist_rgb'] = np.full((t+1,256,256,3), 30+state, np.uint8)
                mask = np.zeros((t+1,256,256),np.uint8)
                mask[:, 32:128, 32:128] = 1
                mask[1] = 0  # valid but invisible, NOT unavailable
                f['observations/wrist_mask'] = mask
                f['observations/wrist_mask_valid'] = np.ones(t+1, bool)
                status = np.zeros(t+1,np.uint8)
                status[1] = 1
                f['observations/wrist_mask_status'] = status
                f['observations/joint_pos'] = np.full((t+1,7), state+target/10,np.float32)
                f['observations/gripper_qpos'] = np.full((t+1,2), .02,np.float32)
                a = np.zeros((t,7),np.float32)
                a[:,0] = np.arange(t) / 10
                a[:,-1] = -1 if target == 0 else 1
                f['actions/control'] = a
                # Sentinel privileged and external camera values must never be read as inputs.
                f['observations/rgb'] = np.full((1,),255,np.uint8)
                f['evaluation/custom_success'] = np.ones(t+1,bool)
            records.append(dict(status='success', config=cfg, result=dict(path=str(path),
                           trajectory_status='success', transitions=t, episode_id=name)))
    index = root / 'successful-trajectories.json'
    index.write_text(json.dumps(records))
    return index


@pytest.fixture
def data(tmp_path):
    index = collection(tmp_path)
    path = tmp_path / 'manifest.json'
    manifest = prepare_manifest(index, path, val_fraction=.25)
    return manifest, path


def test_split_stats_and_wrist_only_chunks(data):
    manifest, _ = data
    groups = {}
    for e in manifest['episodes']:
        group = e['scene'], e['initial_state']
        assert groups.setdefault(group, e['split']) == e['split']
    assert list(groups.values()).count('val') == 1
    train = WristDataset(manifest, 'train', horizon=5, max_open_files=1)
    item = train[2]
    assert set(item) == {CAMERA, 'observation.target_mask', 'observation.target_mask_valid',
                         'observation.state', 'task', 'action', 'action_is_pad'}
    assert item[CAMERA].shape == (3,256,256)
    assert item['observation.state'].shape == (9,)
    assert item['action_is_pad'].tolist() == [False,True,True,True,True]
    assert item['action'][0,0] == pytest.approx(.2)
    assert item['action'][1:].count_nonzero() == 0
    assert train[1]['observation.target_mask_valid'] and train[1]['observation.target_mask'].sum() == 0
    for i in range(len(train)):
        train[i]
        assert len(train._files) <= 1
    values=[]
    for e in train.episodes:
        with h5py.File(e['path'],'r') as f:
            values.append(np.concatenate([f['observations/joint_pos'][:-1],f['observations/gripper_qpos'][:-1]],-1))
    assert np.allclose(np.concatenate(values).mean(0), manifest['normalization']['observation.state']['mean'])
    assert manifest['normalization']['observation.state']['std'][-1] == 1
    train.close()


def test_worker_loading_and_changed_file_detection(data):
    manifest, _ = data
    ds = WristDataset(manifest,'train',3)
    loader = torch.utils.data.DataLoader(ds,batch_size=2,num_workers=2,multiprocessing_context='spawn')
    assert next(iter(loader))[CAMERA].shape == (2,3,256,256)
    path = Path(ds.episodes[0]['path'])
    os.utime(path, ns=(path.stat().st_atime_ns,path.stat().st_mtime_ns+1000))
    with pytest.raises(ValueError,match='changed'):
        ds[0]


def test_unavailable_masks_rejected(tmp_path):
    index = collection(tmp_path)
    record=json.loads(index.read_text())[0]
    with h5py.File(record['result']['path'],'r+') as f:
        f['observations/wrist_mask_valid'][0] = False
        f['observations/wrist_mask_status'][0] = 2
    with pytest.raises(ValueError,match='Unavailable'):
        prepare_manifest(index,tmp_path/'bad.json')


def launch(arguments, ranks=1):
    worker = Path(__file__).with_name('wrist_training_worker.py')
    command = [sys.executable]
    if ranks > 1:
        command += ['-m','torch.distributed.run','--standalone',f'--nproc_per_node={ranks}']
    command += [str(worker),*map(str,arguments)]
    env = dict(os.environ, OMP_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    result = subprocess.run(command,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=150)
    assert result.returncode == 0, result.stdout
    return result.stdout


@pytest.mark.parametrize('ranks',[1,2])
@pytest.mark.parametrize('fusion',['occupancy_linear','sam_dense'])
def test_real_training_tensorboard_and_resume(data,tmp_path,ranks,fusion):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from safetensors.torch import load_file
    _, manifest = data
    base = tmp_path/'base'
    launch(['--make-base',base])
    common=['--mask-fusion-type',fusion,'--mask-in-chans','16',
            '--manifest',manifest,'--base-checkpoint',base,'--device','cpu','--precision','fp32',
            '--steps','2','--batch-size','2','--grad-accum','2','--chunk-size','3','--n-action-steps','2',
            '--workers','0','--warmup-steps','1','--log-every','1','--eval-every','1','--save-every','1',
            '--val-max-samples','5','--action-eval-samples','2']
    output = tmp_path/'resumed'
    launch(common+['--output',output,'--stop-after','1'],ranks)
    checkpoint=output/'checkpoints/step-00000001'
    saved=torch.load(checkpoint/'trainer_state.pt',weights_only=True)
    assert saved['world_size'] == ranks and len(saved['rngs']) == ranks
    launch(common[4:]+['--output',output,'--resume',checkpoint],ranks)
    assert saved['args']['mask_fusion_type'] == fusion
    assert json.loads((output/'run.json').read_text())['args']['mask_fusion_type'] == fusion
    from vision_arm.training.wrist_trainer import arguments, resolve_mask_architecture
    for flags in (['--mask-fusion-type', 'sam_dense' if fusion == 'occupancy_linear' else 'occupancy_linear'],
                  ['--mask-in-chans', '32']):
        args = arguments(list(map(str, common[4:] + ['--output', output, '--resume', checkpoint] + flags)))
        with pytest.raises(ValueError, match='Resume architecture differs'):
            resolve_mask_architecture(args)
    events=EventAccumulator(str(output/'tensorboard')).Reload()
    for tag in ['train/flow_loss','train/mask_grad_norm','val/flow_loss','val/action_mse','val/action_mae_gripper']:
        assert tag in events.Tags()['scalars']
        assert all(np.isfinite(x.value) for x in events.Scalars(tag))
    assert events.Scalars('train/mask_grad_norm')[-1].value > 0
    assert events.Scalars('configuration/world_size')[-1].value == ranks
    assert events.Scalars('configuration/global_batch_size')[-1].value == ranks * 4
    assert events.Scalars('model/mask_parameters')[-1].value > 0
    layer_tags = [tag for tag in events.Tags()['scalars'] if tag.startswith('train/mask_layer_grad_norm/')]
    assert len(layer_tags) == (3 if fusion == 'sam_dense' else 1)
    assert all(np.isfinite(event.value) for tag in layer_tags for event in events.Scalars(tag))
    assert events.Scalars('val/samples')[-1].value == 5  # no rank-padding duplication
    uninterrupted=tmp_path/'uninterrupted'
    launch(common+['--output',uninterrupted],ranks)
    resumed=load_file(str(output/'checkpoints/step-00000002/model.safetensors'))
    continuous=load_file(str(uninterrupted/'checkpoints/step-00000002/model.safetensors'))
    assert resumed.keys()==continuous.keys()
    for key in resumed:
        assert torch.equal(resumed[key],continuous[key]),key


def test_empty_valid_mask_is_explicit_and_unavailable_still_rejected():
    from vision_arm.smolvla.spatial_mask import prepare_mask
    image=torch.zeros(1,3,8,8)
    mask=torch.zeros(1,1,8,8)
    assert not prepare_mask(mask,torch.tensor([True]),image,(8,8),allow_empty_valid=True).any()
    with pytest.raises(ValueError,match='unavailable'):
        prepare_mask(mask,torch.tensor([False]),image,(8,8),allow_empty_valid=True)
