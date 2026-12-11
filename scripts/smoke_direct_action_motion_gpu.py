#!/usr/bin/env python
"""Explicit free-GPU gate, BF16 gradients, two-rank smoke and strict reload evidence."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def check_gpus():
    shared=os.environ.get("DIRECT_MOTION_ALLOW_SHARED_GPU")=="1"
    rows=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total","--format=csv,noheader,nounits"],text=True)
    apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,process_name","--format=csv,noheader"],text=True)
    print("shared_gpu_authorized="+str(shared),rows,apps,flush=True)
    selected=[]
    for row in rows.strip().splitlines():
        index,uuid,util,mem,total=[x.strip() for x in row.split(",")]
        if int(index) not in (0,2): continue
        selected.append(int(index))
        if shared:
            if int(total)-int(mem)<16384:
                raise RuntimeError("GPU "+index+" has less than 16GiB free; no new GPU work started")
        elif any(uuid in app for app in apps.splitlines()) or int(util)>5 or int(mem)>512:
            raise RuntimeError("GPU "+index+" occupied; no GPU work was started")
    if set(selected)!={0,2}: raise RuntimeError("Both physical GPUs 0/2 required")


def main():
    p=argparse.ArgumentParser();p.add_argument("--preparation",required=True);p.add_argument("--output",required=True)
    p.add_argument("--check-only",action="store_true");a=p.parse_args()
    check_gpus()
    if a.check_only: return
    prep=Path(a.preparation);out=Path(a.output)
    if out.exists() or (prep/"gpu-smoke-passed.json").exists(): raise FileExistsError("Existing smoke output/evidence")
    from vision_arm.training.wrist_data import digest
    audit=json.loads((prep/"audit.json").read_text())
    if audit["errors"] or audit["train_val_group_overlap"] or digest(prep/"manifest.json")!=audit["manifest_sha256"]:
        raise ValueError("Complete unchanged dataset audit required")
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="0,2",NPROC="2",TRAIN_PYTHON=sys.executable,
             OMP_NUM_THREADS="2",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    subprocess.run([sys.executable,"-m","pytest","-q","tests/test_direct_action_motion.py","-k","gpu_bf16"],env=env,check=True)
    check_gpus()
    subprocess.run(["scripts/launch_wrist_training.sh","--manifest",str(prep/"manifest.json"),
        "--output",str(out),"--policy-type","direct_action_motion","--chunk-size","5","--n-action-steps","5",
        "--steps","2","--batch-size","8","--grad-accum","2","--workers","0","--precision","bf16",
        "--device","cuda","--backbone-lr","1e-5","--warmup-steps","0","--log-every","1","--eval-every","2",
        "--save-every","2","--val-max-samples","2","--action-eval-samples","2"],env=env,check=True)
    from vision_arm.direct_action_motion.modeling import DirectActionMotionPolicy,DirectActionMotionConfig
    cp=Path(json.loads((out/"latest.json").read_text())["checkpoint"])
    cfg=DirectActionMotionConfig.from_pretrained(cp);cfg.device="cpu"
    DirectActionMotionPolicy.from_pretrained(cp,config=cfg)
    (prep/"gpu-smoke-passed.json").write_text(json.dumps(dict(status="passed",gpus=[0,2],
        checkpoint=str(cp),manifest_sha256=audit["manifest_sha256"],world_size=2,precision="bf16",
        batch_size_per_rank=8,grad_accum=2,shared_gpu_authorized=os.environ.get("DIRECT_MOTION_ALLOW_SHARED_GPU")=="1"),indent=2)+"\n")


if __name__=="__main__": main()
