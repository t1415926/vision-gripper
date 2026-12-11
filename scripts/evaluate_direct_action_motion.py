#!/usr/bin/env python
"""Frozen three-model paired tasks; small deterministic smoke precedes full evaluation."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import numpy as np
import h5py
from vision_arm.training.wrist_data import digest
from vision_arm.validation import runner
from vision_arm.direct_action_motion.adapter import INPUTS
from scripts.smoke_direct_action_motion_gpu import check_gpus


def summarize(rows):
    buckets=defaultdict(list)
    for row in rows:
        labels=["all","source/"+row["group"],"scene/"+row["scene"],"target/"+row["target"]]
        for label in labels: buckets[(row["model"],label)].append(row)
    summary=[]
    for (model,group),items in sorted(buckets.items()):
        completed=[r for r in items if r["result"]["reason"] not in ("error","cancelled")]
        latencies=[v for r in items for v in r["latencies"]]
        reasons={reason:sum(r["result"]["reason"]==reason for r in items)
                 for reason in ("success","timeout","wrong_target","error","cancelled","target_lost","environment_done")}
        jitter=np.array([r["jitter"] for r in items if r["jitter"] is not None])
        summary.append(dict(model=model,group=group,finished=len(items),denominator=len(completed),
            success_rate=reasons["success"]/len(completed) if completed else None,reasons=reasons,
            inference_end_to_end_p50_s=float(np.percentile(latencies,50)) if latencies else None,
            inference_end_to_end_p95_s=float(np.percentile(latencies,95)) if latencies else None,
            mean_episode_action_difference_rms=jitter.mean(0).tolist() if len(jitter) else None))
    return summary


def main():
    p=argparse.ArgumentParser();p.add_argument("--preparation",required=True)
    p.add_argument("--checkpoint",required=True);p.add_argument("--output",required=True)
    p.add_argument("--full",action="store_true");p.add_argument("--smoke-report")
    p.add_argument("--static-only",action="store_true")
    a=p.parse_args();check_gpus()
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="0,2": raise ValueError("Explicit CUDA_VISIBLE_DEVICES=0,2 required")
    prep,cp,out=map(Path,(a.preparation,a.checkpoint,a.output))
    if out.exists(): raise FileExistsError(out)
    audit=json.loads((prep/"audit.json").read_text())
    if audit["errors"]: raise ValueError("Failed data audit")
    checkpoint_hash=digest(cp/"model.safetensors")
    if a.full:
        if not a.smoke_report: raise ValueError("Full evaluation requires prior smoke report")
        smoke=json.loads(Path(a.smoke_report).read_text())
        if not smoke["pipeline_passed"] or smoke["checkpoint_sha256"]!=checkpoint_hash:
            raise ValueError("Smoke evidence must pass for this exact checkpoint")
    frozen=json.loads((prep/"paired-manifest.json").read_text())
    cases=[(i,c) for i,c in enumerate(frozen["cases"]) if not a.static_only or c["group"]=="static"]
    if not a.full:
        selected=[];counts=defaultdict(int)
        for i,c in cases:
            if counts[c["group"]]<2: selected.append((i,c));counts[c["group"]]+=1
        cases=selected
    models={}
    for label,base in zip(("static50k","mixed50k"),audit["baselines"]):
        models[label]=dict(adapter="vision_mask_flow",checkpoint=base["checkpoint"],device="cuda:0",num_steps=1)
        if digest(Path(base["checkpoint"])/"model.safetensors")!=base["hashes"]["model.safetensors"]:
            raise ValueError("Baseline checkpoint changed")
    models["direct_motion"]=dict(adapter="direct_action_motion",checkpoint=str(cp.resolve()),device="cuda:0")
    out.mkdir(parents=True)
    runner.save_json(out/"plan.json",dict(source_sha256=digest(prep/"paired-manifest.json"),
        checkpoint_sha256=checkpoint_hash,cases=[i for i,c in cases],models=models,
        execute_steps=5,control_hz=20,mode="full" if a.full else "smoke"))
    original=runner.GraspBackend
    rows=[];current={};pair_states={}
    class CheckedBackend(original):
        def reset(self,folder):
            identity=super().reset(folder);o,_=self.observe();case=current["case"]
            with h5py.File(case["episode"]["path"],"r") as f:
                times=f["observations/sim_time"][:];index=int(np.argmin(abs(times-o.sim_time)))
                state=np.r_[f["observations/joint_pos"][index],f["observations/gripper_qpos"][index]]
                checks=dict(source_frame=index,source_time=float(times[index]),actual_time=float(o.sim_time),
                    rgb_equal=bool(np.array_equal(f["observations/wrist_rgb"][index],o.rgb)),
                    mask_equal=bool(np.array_equal(f["observations/wrist_mask"][index],o.mask)),
                    state_max_abs=float(np.max(abs(state-o.state))))
            runner.save_json(folder/"source-initial-check.json",checks)
            if not checks["rgb_equal"] or not checks["mask_equal"] or checks["state_max_abs"]>1e-5 or abs(checks["source_time"]-o.sim_time)>1e-6:
                raise ValueError("Frozen source initial observation mismatch")
            initial=np.load(folder/"initial-state.npy")
            if current["index"] in pair_states and not np.array_equal(initial,pair_states[current["index"]]):
                raise ValueError("Three-model initial simulator states differ")
            pair_states[current["index"]]=initial.copy()
            return identity
    runner.GraspBackend=CheckedBackend
    try:
        for index,case in cases:
            order=list(models);order=order[index%3:]+order[:index%3]
            for label in order:
                if shutil.disk_usage(out).free<150*1024**3: raise RuntimeError("150GiB reserve required")
                folder=out/f"case-{index:04d}-{label}"
                current.update(index=index,case=case)
                cfg=dict(backend="grasp",scene=case["scene"],model=models[label],execute_steps=5,
                    max_steps=case["scene"]["max_steps"],control_hz=20,empty_mask_policy="continue",
                    noise_seed=frozen["noise_seed"],warmup_queries=1,
                    inputs=INPUTS if label=="direct_motion" else ["wrist_rgb","target_mask","joint_pos","gripper_qpos"])
                result=runner.run(cfg,folder)
                latencies=[]
                for line in (folder/"events.jsonl").read_text().splitlines():
                    e=json.loads(line)
                    if e["event"]=="query": latencies.append(e["timing"]["end_to_end"])
                actions=[np.load(path)["executed"] for path in sorted((folder/"actions").glob("*.npz"))]
                jitter=np.sqrt((np.diff(np.array(actions),axis=0)**2).mean(0)).tolist() if len(actions)>1 else None
                row=dict(case_index=index,model=label,group=case["group"],scene=case["scene"]["task_name"],
                         target=case["scene"]["target"],result=result,latencies=latencies[1:],jitter=jitter)
                rows.append(row);runner.save_json(out/"episodes.json",rows)
                runner.save_json(out/"summary.json",summarize(rows))
                print(json.dumps(dict(case=index,model=label,reason=result["reason"])),flush=True)
                if result["reason"] in ("error","cancelled"): raise RuntimeError("Stopped for review: "+str(folder))
        runner.save_json(out/"completion.json",dict(pipeline_passed=True,checkpoint_sha256=checkpoint_hash,
                         episodes=len(rows),cases=len(cases),closed_loop_success_is_reported_separately=True))
    finally: runner.GraspBackend=original


if __name__=="__main__": main()
