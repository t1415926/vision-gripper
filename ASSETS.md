# External Assets

This directory contains symlinks only. Source datasets, checkpoints, and training run outputs remain at their original paths under `/aidata/Dts/vison-arm/outputs/`.

| Link | Source |
|---|---|
| `datasets/flow-static-dynamic` | `outputs/training-prepared/static-dynamic-sampled-20261111-192810` |
| `datasets/spatial-v2-12300` | `outputs/spatial-v2-dataset-12300-20261117` |
| `datasets/spatial-v2-r50-training` | `outputs/spatial-v2-r50-training-20261120` |
| `datasets/early-close-v1` | `outputs/early-close-dataset-v1-20261202` |
| `datasets/multiview-earlyclose-v1` | `outputs/multiview-earlyclose-v1-20261209` |
| `datasets/multiview-anchor-gripper-mask-v1` | `outputs/multiview-earlyclose-anchor-v2-20261210` |
| `datasets/gripper-mask-sidecar-v1` | `outputs/gripper-mask-sidecar-v1-20261210` |
| `runs/flow-r50-static-dynamic` | `outputs/training-runs/vision-resnet50-static-dynamic-sampled-formal-50k-20261111-192810` |
| `runs/spatial-v2-r50` | `outputs/training-runs/spatial-v2-resnet50-20261120` |
| `runs/act-sam-r50-grid8` | `outputs/training-runs/act-sam-r50-grid8-official-joint-full-20261129-000224` |
| `runs/act-r18-earlyclose` | `outputs/training-runs/act-r18-earlyclose-delta10-300k-20261203` |
| `runs/act-r18-multiview-gripper-mask` | `outputs/training-runs/act-r18-multiview-anchor-gripper-mask-v1-4gpu-20261211` |

The links are machine-local to `ai-lab`. They are deliberately not Git submodules and do not make the data portable. Check each run's `latest.json`, `best.json`, checkpoint `COMPLETE`, manifest, and report before selecting a model.
