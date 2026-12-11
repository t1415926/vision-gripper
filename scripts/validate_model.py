"""CLI and worker entry point for the validation platform."""
import argparse
import itertools
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'.local/smolvla-deps/lerobot-9f45b7b37cc4b33f8ecdb503aa4d209370bd528d/src')]
for k,v in {'MUJOCO_GL':'egl','PYOPENGL_PLATFORM':'egl','MUJOCO_EGL_DEVICE_ID':'0','LIBERO_CONFIG_PATH':str(ROOT/'.local/libero'),'TOKENIZERS_PARALLELISM':'false','HF_HUB_OFFLINE':'1'}.items(): os.environ.setdefault(k,v)
from vision_arm.validation.runner import run,new_run,save_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    for name in ('run','preview','motion-preview'):
        q=sub.add_parser(name); q.add_argument('config'); q.add_argument('--root',default='outputs/validation'); q.add_argument('--folder')
    q=sub.add_parser('stop'); q.add_argument('source')
    q=sub.add_parser('replay'); q.add_argument('source'); q.add_argument('--root',default='outputs/validation')
    q=sub.add_parser('batch'); q.add_argument('manifest'); q.add_argument('--root',default='outputs/validation')
    q=sub.add_parser('catalog'); q.add_argument('--checkpoint',default='outputs/training-runs/wrist-smolvla-v1/checkpoints/step-00030000'); q.add_argument('--output',default='configs/validation/catalog.json')
    q=sub.add_parser('serve'); q.add_argument('--root',default='outputs/validation'); q.add_argument('--catalog',default='configs/validation/catalog.json'); q.add_argument('--port',type=int,default=8765)
    a=p.parse_args()
    if a.command=='stop':
        folder=Path(a.source)
        state=json.loads((folder/'status.json').read_text())
        if state['status'] not in ('starting','running'): raise ValueError('Run is not active')
        (folder/'CANCEL').touch(); print('Cancellation requested; worker will finalize at next cooperative point'); return
    if a.command=='serve':
        from vision_arm.validation.web import serve
        serve(a.root,a.catalog,a.port); return
    if a.command=='catalog':
        import h5py
        from vision_arm.data_generation.layouts import get_layout
        cp=Path(a.checkpoint).resolve(); m=json.loads((cp.parent.parent/'manifest.json').read_text())
        scenes={}
        for e in m['episodes']:
            if e['split']=='val' and e['scene'] not in scenes:
                with h5py.File(e['path']) as f: c=json.loads(f.attrs['metadata_json'])['config']
                scenes[e['scene']]={'config':c,'targets':sorted(get_layout(e['scene'])['targets']), 'initial_state_count':len(get_layout(e['scene'])['initial_seeds'])}
        save_json(a.output,dict(scenes=scenes,models={'wrist-smolvla-v1':dict(adapter='mask_smolvla',checkpoint=str(cp),chunk_size=50,num_steps=10,device='cuda:0')})); return
    if a.command=='batch':
        m=json.loads(Path(a.manifest).read_text()); batch=new_run(a.root); rows=[]
        # Explicit shared case list: every model runs every case once, no retries.
        save_json(batch/'manifest.json',m)
        for case,model in itertools.product(m['cases'],m['models']):
            c={**m['base'],**case,'model':model}; folder=new_run(batch)
            r=run(c,folder); rows.append(dict(run_id=folder.name,model=model,case=case,result=r))
            save_json(batch/'runs.json',rows)
        from vision_arm.validation.summary import summarize
        summarize(rows,batch); print(batch); return
    if a.command=='replay':
        c=json.loads((Path(a.source)/'config.json').read_text()); folder=new_run(a.root)
        result=run(c,folder,replay=a.source)
    else:
        c=json.loads(Path(a.config).read_text()); folder=Path(a.folder) if a.folder else new_run(a.root)
        result=run(c,folder,preview=a.command=='preview',motion_preview=a.command=='motion-preview')
    print(json.dumps(dict(folder=str(folder),result=result),ensure_ascii=False))
    if result['status']=='error': sys.exit(1)

if __name__=='__main__': main()
