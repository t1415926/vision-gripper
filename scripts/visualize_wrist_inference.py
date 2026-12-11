"""Offline inference on held-out expert observations; NOT a policy rollout."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
source = ROOT / '.local/smolvla-deps/lerobot-9f45b7b37cc4b33f8ecdb503aa4d209370bd528d/src'
if source.is_dir():
    sys.path.insert(0, str(source))

import numpy as np
import torch
from torch.utils.data import default_collate
from vision_arm.training.wrist_data import CAMERA, WristDataset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--episode-index', type=int, default=0, help='Index within validation episodes')
    p.add_argument('--stride', type=int, default=5)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if a.stride < 1 or a.episode_index < 0:
        p.error('stride must be positive and episode-index nonnegative')
    cp = Path(a.checkpoint).resolve()
    if not (cp / 'COMPLETE').is_file():
        raise ValueError('Expected a complete training checkpoint')
    manifest = json.loads((cp.parent.parent / 'manifest.json').read_text())
    from vision_arm.smolvla.configuration_mask_smolvla import MaskSmolVLAConfig
    from vision_arm.smolvla.modeling_mask_smolvla import MaskSmolVLAPolicy
    from vision_arm.smolvla.processor_mask_smolvla import make_mask_smolvla_pre_post_processors
    cfg = MaskSmolVLAConfig.from_pretrained(cp)
    cfg.device = a.device
    ds = WristDataset(manifest, 'val', cfg.chunk_size)
    ep = ds.episodes[a.episode_index]
    offset = ds.ends[a.episode_index-1] if a.episode_index else 0
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(a.seed)
    policy = MaskSmolVLAPolicy.from_pretrained(cp, config=cfg).to(a.device).eval()
    stats = torch.load(cp / 'normalization_stats.pt', map_location='cpu', weights_only=True)
    pre, _ = make_mask_smolvla_pre_post_processors(cfg, stats)
    mean, std = (stats['action'][k].to(a.device) for k in ('mean', 'std'))
    times, predicted, targets, images = [], [], [], []
    sse, count = 0., 0
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    try:
        with torch.inference_mode(), imageio.get_writer(out / 'offline-preview.mp4', fps=20/a.stride,
                codec='libx264', pixelformat='yuv420p', macro_block_size=1) as writer:
            for t in range(0, ep['transitions'], a.stride):
                raw = ds[offset+t]
                # Labels and padding are kept exclusively for scoring, not passed to inference.
                inputs = {k:v for k,v in raw.items() if k not in ('action', 'action_is_pad')}
                batch = pre(default_collate([inputs]))
                with torch.autocast(device_type=torch.device(a.device).type, dtype=torch.bfloat16,
                                    enabled=a.device.startswith('cuda')):
                    prediction = policy.predict_action_chunk(batch).float()[0] * std + mean
                prediction = prediction.cpu().numpy()
                length = int((~raw['action_is_pad']).sum())
                target = raw['action'].numpy()
                if not np.isfinite(prediction).all():
                    raise ValueError('Nonfinite prediction')
                sse += float(((prediction[:length] - target[:length])**2).sum())
                count += length * 7
                times.append(t); predicted.append(prediction[0]); targets.append(target[0])
                rgb = raw[CAMERA].permute(1,2,0).numpy()
                mask = raw['observation.target_mask'][0].numpy().astype(bool)
                overlay = rgb.copy()
                overlay[mask] = (.6*rgb[mask] + .4*np.array([30,240,70])).astype(np.uint8)
                canvas = Image.new('RGB',(768,352),(20,24,30))
                canvas.paste(Image.fromarray(rgb),(0,64)); canvas.paste(Image.fromarray(overlay),(256,64))
                d=ImageDraw.Draw(canvas)
                d.text((8,8),'OFFLINE: expert observations; model actions NOT executed',fill='white')
                d.text((8,30),f'Validation episode {a.episode_index} | t={t} | step {cp.name}',fill='white')
                d.text((8,330),'Wrist RGB                         Target mask overlay',fill='white')
                d.text((525,64),'       expert     predicted',fill='white')
                for j,name in enumerate(['dx','dy','dz','dRx','dRy','dRz','grip']):
                    d.text((525,90+j*27),f'{name:4} {target[0,j]:+.3f}    {prediction[0,j]:+.3f}',fill='white')
                writer.append_data(np.asarray(canvas))
                images.append(np.asarray(canvas))
    finally:
        ds.close()
    np.savez(out/'actions.npz',steps=times,predicted_first_action=predicted,expert_first_action=targets)
    selected=np.linspace(0,len(images)-1,min(4,len(images)),dtype=int)
    imageio.imwrite(out/'contact-sheet.png',np.concatenate([images[i] for i in selected],axis=0))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,2,figsize=(12,10),sharex=True)
    predicted,targets=np.array(predicted),np.array(targets)
    for i,name in enumerate(['dx','dy','dz','dRx','dRy','dRz','gripper']):
        ax=axes.flat[i]; ax.plot(np.array(times)/20,targets[:,i],label='expert'); ax.plot(np.array(times)/20,predicted[:,i],label='predicted');ax.set_title(name);ax.grid(alpha=.2)
    axes.flat[-1].axis('off');axes.flat[0].legend();fig.supxlabel('Expert trajectory time (s)')
    fig.suptitle('Offline first-action predictions on expert observations (no rollout)')
    fig.tight_layout();fig.savefig(out/'actions.png',dpi=160);plt.close(fig)
    result=dict(mode='offline_teacher_observations_not_closed_loop',checkpoint=str(cp),episode=ep,
        stride=a.stride,seed=a.seed,queries=len(times),full_valid_chunk_mse=sse/count,
        first_action_mae=np.abs(predicted-targets).mean(0).tolist(),
        first_action_out_of_range_fraction=float((np.abs(predicted)>1).mean()),
        note='Single deterministically selected validation episode; no clipping; not a success-rate estimate.')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__ == '__main__':
    main()
