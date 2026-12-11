"""Plot and tabulate benchmark_wrist_latency.py output (no GPU required)."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory');a=p.parse_args()
r=Path(a.directory);s=json.loads((r/'summary.json').read_text());meta=json.loads((r/'metadata.json').read_text())
keys=sorted(s,key=int,reverse=True)
fig,axes=plt.subplots(1,3,figsize=(15,4.5))
x=np.arange(len(keys));w=.24
for j,(field,label) in enumerate([('p50_ms','P50'),('p95_ms','P95'),('p99_ms','P99')]):
    axes[0].bar(x+(j-1)*w,[s[k]['decision'][field] for k in keys],width=w,label=label)
axes[0].axhline(100,color='gray',linestyle='--',linewidth=1);axes[0].axhline(50,color='gray',linestyle=':',linewidth=1)
axes[0].set_ylabel('Decision latency (ms)');axes[0].legend();axes[0].set_title(f"Batch 1, warmed up, {s[keys[0]]['decision']['n']} calls per setting")
for field,label in [('valid_chunk_mse','Full valid chunk'),('first5_mse','First 5 actions'),('first_action_mse','First action')]:
    axes[1].plot(x,[s[k]['quality'][field] for k in keys],marker='o',label=label)
axes[1].legend();axes[1].set_ylabel('Action MSE');axes[1].set_title('Paired observations and flow noise')
for hz in [4,10,20]:
    axes[2].plot(x,[100*s[k]['deadline_miss_fraction'][str(hz)] for k in keys],marker='o',label=f'{hz} Hz deadline')
axes[2].legend();axes[2].set_ylabel('Calls exceeding deadline (%)');axes[2].set_title('Inference only; no camera/mask latency')
for ax in axes:
    ax.set_xticks(x,keys);ax.set_xlabel('Flow integration steps');ax.grid(axis='y',alpha=.2)
fig.suptitle(f"SmolVLA wrist | {Path(meta['checkpoint']).name} | {meta['args']['precision']} | {meta['chunk_size']}-action prediction")
fig.tight_layout();fig.savefig(r/'latency-quality.png',dpi=160)
lines=['| 积分步数 | 平均 ms | P50 ms | P95 ms | P99 ms | 推理吞吐 次/s | 全块 MSE | 前5步 MSE |',
       '|---:|---:|---:|---:|---:|---:|---:|---:|']
for k in keys:
    v=s[k];d=v['decision'];q=v['quality']
    lines.append(f"| {k} | {d['mean_ms']:.1f} | {d['p50_ms']:.1f} | {d['p95_ms']:.1f} | {d['p99_ms']:.1f} | {v['sustained_calls_per_second']:.2f} | {q['valid_chunk_mse']:.5f} | {q['first5_mse']:.5f} |")
(r/'table.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
