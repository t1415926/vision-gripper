#!/usr/bin/env python
"""Read-only full dataset audit and immutable baseline/task evidence snapshot."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import h5py
import numpy as np
from vision_arm.direct_action_motion.motion import MOTION_SPEC
from vision_arm.training.wrist_data import digest


def audit_episode(e):
    try:
        st=Path(e["path"]).stat()
        if st.st_size!=e["size"] or st.st_mtime_ns!=e["mtime_ns"]: raise ValueError("manifest stat mismatch")
        with h5py.File(e["path"],"r") as f:
            n=e["transitions"]+1
            pos=f["observations/eef_pos"][:]
            quat=f["observations/eef_quat"][:]
            times=f["observations/sim_time"][:]
            if pos.shape!=(n,3) or quat.shape!=(n,4) or times.shape!=(n,): raise ValueError("pose/time alignment")
            if not all(np.isfinite(x).all() for x in (pos,quat,times)): raise ValueError("nonfinite")
            if (np.linalg.norm(quat,axis=-1)<1e-8).any(): raise ValueError("invalid quaternion")
            dt=np.diff(times)
            if not np.allclose(dt,.05,atol=1e-8,rtol=0): raise ValueError("not 20Hz")
        return dict(count=len(dt),minimum=float(dt.min()),maximum=float(dt.max()))
    except Exception as exc:
        return dict(error=dict(path=e["path"],error=str(exc)))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",required=True)
    p.add_argument("--manifest",required=True)
    a=p.parse_args()
    out=Path(a.output)
    if (out/"audit.json").exists(): raise FileExistsError("Completed audit exists")
    out.mkdir(parents=True,exist_ok=True)
    manifest=Path(a.manifest)
    m=json.loads(manifest.read_text())
    if (out/"manifest.json").exists():
        if digest(out/"manifest.json")!=digest(manifest): raise ValueError("Existing preparation manifest differs")
    else: (out/"manifest.json").write_bytes(manifest.read_bytes())
    errors=[];groups=Counter();interval_min=float("inf");interval_max=0.;count=0
    train={(e["scene"],e["initial_state"]) for e in m["episodes"] if e["split"]=="train"}
    val={(e["scene"],e["initial_state"]) for e in m["episodes"] if e["split"]=="val"}
    if train & val: errors.append("train/val scene-initial-state overlap")
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i,(e,result) in enumerate(zip(m["episodes"],pool.map(audit_episode,m["episodes"],chunksize=8))):
            if "error" in result: errors.append(result["error"])
            else:
                count+=result["count"]
                interval_min=min(interval_min,result["minimum"])
                interval_max=max(interval_max,result["maximum"])
            groups["{}/{}/{}".format(e["split"],e.get("source","unknown"),e.get("speed_cm_s",0))]+=1
            if (i+1)%1000==0:
                progress=dict(audited=i+1,total=len(m["episodes"]),errors=len(errors))
                (out/"audit-progress.json").write_text(json.dumps(progress)+"\n")
                print(json.dumps(progress),flush=True)
    baselines=[]
    for name in ("vision-resnet50-imagenet-4gpu-20261105-150649","vision-resnet50-static-dynamic-sampled-formal-50k-20261111-192810"):
        root=Path("outputs/training-runs")/name
        dest=out/name;dest.mkdir()
        latest=json.loads((root/"latest.json").read_text());cp=Path(latest["checkpoint"])
        hashes={}
        for filename in ("config.json","model.safetensors","normalization_stats.pt","COMPLETE"):
            hashes[filename]=digest(cp/filename)
            if filename!="model.safetensors": (dest/filename).write_bytes((cp/filename).read_bytes())
        for filename in ("latest.json","run.json","resolved-experiment.json","EXPERIMENT.md"):
            if (root/filename).exists(): (dest/filename).write_bytes((root/filename).read_bytes())
        bm=json.loads((root/"manifest.json").read_text())
        baselines.append(dict(name=name,checkpoint=str(cp.resolve()),hashes=hashes,
               manifest_sha256=digest(root/"manifest.json"),summary=bm["summary"],
               available_inputs=["wrist_rgb","target_mask","joint_pos","gripper_qpos"],eef_history=False))
    tasks=Path("outputs/validation/mixed-vs-static-1step-20261112-101624")
    for filename in ("manifest.json","summary.json","README.md","parallel-config.json","preflight-passed.json"):
        (out/("paired-"+filename)).write_bytes((tasks/filename).read_bytes())
    subprocess.run(["nvidia-smi"],stdout=(out/"nvidia-smi.txt").open("w"),check=True)
    subprocess.run(["ps","-eo","user,pid,ppid,args"],stdout=(out/"processes.txt").open("w"),check=True)
    taskm=json.loads((tasks/"manifest.json").read_text())
    report=dict(manifest=str(manifest.resolve()),manifest_sha256=digest(manifest),episodes=len(m["episodes"]),
        transitions=count,dt_min=interval_min,dt_max=interval_max,groups=dict(groups),motion_spec=MOTION_SPEC,
        errors=errors,train_val_group_overlap=len(train & val),baselines=baselines,
        paired_tasks=dict(path=str(tasks),sha256=digest(tasks/"manifest.json"),cases=len(taskm["cases"]),
             static_cases=sum(c["episode"].get("source")=="static" for c in taskm["cases"]),
             note="Live incomplete summary snapshot; never claim final paired success rates"))
    (out/"audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)
    if errors: raise SystemExit(1)


if __name__=="__main__": main()
