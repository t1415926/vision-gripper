"""Read-only quality report and upright RGB + target-mask video (no extra flip)."""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np
import cv2
import imageio.v2 as imageio
from vision_arm.datasets.quality import check_episode, file_hash
from vision_arm.datasets.schema import ExpertPhase


def overlay(rgb,mask,alpha=.4):
    if rgb.dtype!=np.uint8 or mask.dtype!=np.uint8 or mask.shape!=rgb.shape[:2] or np.any(mask>1):
        raise ValueError('Expected aligned uint8 RGB and binary mask')
    output=rgb.copy();selected=mask.astype(bool)
    output[selected]=np.rint((1-alpha)*rgb[selected]+alpha*np.array([40,230,60])).astype(np.uint8)
    return output


def render_frame(rgb,mask,target,index,n,phase,outcome,reason,valid):
    picture=overlay(rgb,mask)
    # Dataset already uses vertical_flip_only. Never flip or rotate here.
    canvas=np.zeros((picture.shape[0]+80,max(640,picture.shape[1]),3),dtype=np.uint8)
    canvas[80:80+picture.shape[0],:picture.shape[1]]=picture
    lines=[f'Target: {target} | obs {index}/{n}',
           f'Phase: {phase} | mask: {"valid" if valid else "UNAVAILABLE"}',
           f'Final: {outcome} | {reason}']
    for y,line in zip((20,43,66),lines):cv2.putText(canvas,line,(8,y),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
    return canvas


def inspect(path,output,*,video=True):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    report=check_episode(path)
    try:
        if report['data_status']=='valid' and video:
            from contextlib import ExitStack
            import csv
            with h5py.File(path,'r') as f, ExitStack() as stack:
                meta=json.loads(f.attrs['metadata_json']);n=report['transitions'];fps=meta['config']['control_hz']
                cameras=[('agentview','')]
                if meta['format_version']=='1.2.0':cameras.append(('robot0_eye_in_hand','wrist_'))
                selected=set(np.linspace(0,n,6,dtype=int).tolist());previews={camera:[] for camera,_ in cameras}
                writers={}
                for camera,prefix in cameras:
                    for kind in ('rgb','mask','overlay'):
                        name=('overlay.mp4' if camera=='agentview' and kind=='overlay' else camera+'-'+kind+'.mp4')
                        writers[(camera,kind)]=(name,stack.enter_context(imageio.get_writer(output/name,fps=fps,
                            codec='libx264',pixelformat='yuv420p',macro_block_size=1)))
                combined=stack.enter_context(imageio.get_writer(output/'paired-overlay.mp4',fps=fps,
                    codec='libx264',pixelformat='yuv420p',macro_block_size=1)) if len(cameras)>1 else None
                for i in range(n+1):
                    phase=(ExpertPhase(int(f['actions/expert_phase'][i])).name if i<n else
                           'TERMINAL (last '+ExpertPhase(int(f['actions/expert_phase'][n-1])).name+')')
                    panels=[]
                    for camera,prefix in cameras:
                        rgb=f['observations/'+prefix+'rgb'][i];mask=f['observations/'+prefix+'mask'][i]
                        frame=render_frame(rgb,mask,meta['target_identity'],i,n,phase,report['task_outcome'],
                            meta['termination_reason'],bool(f['observations/'+prefix+'mask_valid'][i]))
                        cv2.putText(frame,camera,(rgb.shape[1]+8,110),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
                        writers[(camera,'rgb')][1].append_data(rgb)
                        writers[(camera,'mask')][1].append_data(np.repeat((mask*255)[...,None],3,axis=2))
                        writers[(camera,'overlay')][1].append_data(frame)
                        panels.append(frame)
                        if i in selected:previews[camera].append(frame)
                    if combined:combined.append_data(np.concatenate(panels,axis=1))
                for camera,_ in cameras:
                    name='contact-sheet.png' if camera=='agentview' else camera+'-contact-sheet.png'
                    imageio.imwrite(output/name,np.concatenate(previews[camera],axis=0))
                # One sequence, shared by both views. No action for terminal obs_N.
                np.save(output/'actions.npy',f['actions/control'][:],allow_pickle=False)
                with (output/'actions.csv').open('x',newline='') as stream:
                    csv_writer=csv.writer(stream);csv_writer.writerow(['step','sim_time','expert_phase','dx','dy','dz','rx','ry','rz','gripper'])
                    for i in range(n):csv_writer.writerow([i,float(f['actions/sim_time'][i]),int(f['actions/expert_phase'][i]),*map(float,f['actions/control'][i])])
            videos=[]
            for file in sorted(output.glob('*.mp4')):
                reader=imageio.get_reader(file);info=reader.get_meta_data();count=sum(1 for _ in reader);reader.close()
                if count!=n+1:raise ValueError('Encoded video frame count mismatch: '+file.name)
                videos.append({'path':str(file.resolve()),'frames':count,'codec':info.get('codec'),'pixel_format':info.get('pix_fmt')})
            report['visualization']={'status':'pass','path':str((output/'overlay.mp4').resolve()),'frames':n+1,
                'fps':fps,'videos':videos, 'actions':{'path':str((output/'actions.npy').resolve()),'shape':[n,7],
                'dtype':'float32','shared_by_cameras':[camera for camera,_ in cameras]},
                'orientation':'stored upright pixels; no additional flip','alpha':.4,
                'mask_video_note':'Lossy display only; exact binary masks remain lossless in HDF5',
                'terminal_label':'no terminal action; last executed phase shown separately'}
        else:
            report['visualization']={'status':'skipped','reason':'disabled' if not video else 'data_corruption'}
    except Exception as exc:
        report['visualization']={'status':'fail','detail':f'{type(exc).__name__}: {exc}'}
    report['source_unchanged']=file_hash(path)==report.get('source_sha256') if Path(path).is_file() else None
    with (output/'quality.json').open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('episode');p.add_argument('--output',required=True);p.add_argument('--no-video',action='store_true');a=p.parse_args()
    report=inspect(a.episode,a.output,video=not a.no_video)
    print(json.dumps(report,indent=2))
    return 0 if report['data_status']=='valid' and report['visualization']['status']!='fail' and report['source_unchanged'] else 2
if __name__=='__main__':raise SystemExit(main())
