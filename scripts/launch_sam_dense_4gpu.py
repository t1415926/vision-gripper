#!/usr/bin/env python3
"""Prepare/check or launch the four-GPU SAM-dense experiment on ai-lab."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def resume_checkpoint(output):
    output = Path(output).resolve()
    latest = output / 'latest.json'
    if not latest.is_file():
        raise ValueError(f'No SAM-dense checkpoint in {output}; run smoke or train first')
    checkpoint = Path(json.loads(latest.read_text())['checkpoint']).resolve()
    if checkpoint.parent != (output / 'checkpoints').resolve():
        raise ValueError('Resume checkpoint must belong to this experiment checkpoints directory')
    if not (checkpoint / 'COMPLETE').is_file():
        raise ValueError('Latest checkpoint is incomplete')
    cfg = json.loads((checkpoint / 'config.json').read_text())
    if cfg.get('mask_fusion_type', 'occupancy_linear') != 'sam_dense' or cfg.get('mask_in_chans', 16) != 16:
        raise ValueError('Resume requires this SAM-dense architecture, not the previous linear model')
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['check', 'smoke', 'train', 'resume'], nargs='?', default='check')
    parser.add_argument('--output', default='outputs/training-runs/wrist-smolvla-sam-dense-v1')
    parser.add_argument('--min-free-memory-mib', type=int, default=8192,
                        help='Shared GPUs allowed; minimum free memory per GPU before launch')
    args = parser.parse_args()
    if args.min_free_memory_mib < 1:
        parser.error('min-free-memory-mib must be positive')
    os.chdir(ROOT)
    baseline = ROOT / 'outputs/training-runs/wrist-smolvla-v1/run.json'
    saved = json.loads(baseline.read_text())
    if saved['world_size'] != 4 or saved['global_batch_size'] != 64:
        raise ValueError('Expected the verified four-GPU, global-batch-64 baseline')
    config = dict(saved['args'])
    output = Path(args.output).resolve()
    config.update(output=str(output), mask_fusion_type='sam_dense', mask_in_chans=16,
                  resume=None, stop_after=None)
    if args.mode == 'resume':
        checkpoint = resume_checkpoint(output)
        config.update(resume=str(checkpoint), base_checkpoint=None)
    elif output.exists():
        raise FileExistsError(f'{output} already exists; use resume or a new --output')
    if args.mode == 'smoke':
        config['stop_after'] = 10
    for path in (ROOT / config['manifest'], ROOT / saved['args']['base_checkpoint'] / 'model.safetensors'):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = json.loads((ROOT / config['manifest']).read_text())
    if hashlib.sha256((ROOT / config['manifest']).read_bytes()).hexdigest() != saved['manifest_sha256']:
        raise ValueError('Manifest differs from the baseline experiment')
    for episode in manifest['episodes']:
        if not Path(episode['path']).is_file():
            raise FileNotFoundError(episode['path'])
    free_gib = shutil.disk_usage(ROOT).free / 1024**3
    if free_gib < 100:
        raise RuntimeError(f'Only {free_gib:.1f} GiB free; reserve at least 100 GiB for checkpoints')
    query = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,memory.used,utilization.gpu,memory.free',
                                     '--format=csv,noheader,nounits'], text=True)
    rows = list(csv.reader(io.StringIO(query), skipinitialspace=True))
    devices = {row[0].strip(): row for row in rows}
    selected = ['0', '1', '2', '3']
    if any(index not in devices for index in selected):
        raise RuntimeError('Four physical GPUs 0,1,2,3 are required')
    insufficient = [index for index in selected if int(devices[index][5]) < args.min_free_memory_mib]
    command = ['bash', 'scripts/launch_wrist_training.sh']
    for key, value in config.items():
        if value is not None:
            command += ['--' + key.replace('_', '-'), str(value)]
    print(json.dumps(dict(mode=args.mode, world_size=4, global_batch_size=64,
                         free_gib=round(free_gib, 1), gpu_rows=rows, insufficient_memory_gpus=insufficient,
                         shared_gpus_allowed=True, min_free_memory_mib=args.min_free_memory_mib,
                         tensorboard=str(output / 'tensorboard'), configuration=config), indent=2), flush=True)
    print('CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC=4 ' + shlex.join(command), flush=True)
    if insufficient:
        print(f'BLOCKED: GPUs {insufficient} have less than {args.min_free_memory_mib} MiB free.', file=sys.stderr)
        return 2
    if args.mode == 'check':
        print('Preflight passed; no training launched.')
        return 0
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0,1,2,3', NPROC='4',
               TRAIN_PYTHON='/home/Dts/.conda/envs/Dts/bin/python', HF_HUB_OFFLINE='1',
               PYTHONUNBUFFERED='1', TORCH_NCCL_ASYNC_ERROR_HANDLING='1')
    # torchrun remains the foreground process in the tmux training pane.
    os.execvpe(command[0], command, env)


if __name__ == '__main__':
    raise SystemExit(main())
