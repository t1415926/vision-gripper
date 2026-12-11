# vison-grip

`ai-lab:/aidata/Dts/vison-grip` is a Git archive and code snapshot for vision-arm grasping experiments. Each version branch has a `VERSION.md` describing the experiment, training command, dataset manifest, and representative checkpoint.

## Version branches

- `flow-dynamic-v1`: ResNet-50 Flow static/dynamic baseline; dynamic validation 702/719 (97.64%).
- `spatial-experts-v2`: four spatial grasp experts and multi-expert SFT data.
- `act-sam-r50-grid8`: ACT CVAE with SAM-style mask fusion and R50/Grid8.
- `act-r18-earlyclose`: ACT R18 trained with regenerated early-close data; selected 330k/340k/370k checkpoints reached 195/200 stable grasps.
- `act-r18-multiview-gripper-mask`: eight-view and gripper-mask experiment; data generation completed, latest run stopped at 80k and has no final closed-loop result.

Switch versions with `git switch <branch>`.

## Large assets

Datasets and weights remain in their original locations. `/aidata/Dts/vison-grip-assets` contains symlinks to datasets and training runs; it is outside this Git repository. See `ASSETS.md` and each version's `VERSION.md`. No large data or checkpoint files are stored in Git.

Training scripts depend on the original ai-lab Python environment and source paths. Use a fresh output directory for every reproduction run. Historical result numbers refer to saved reports, not a new evaluation of this snapshot.

## Source

Code snapshot from `/aidata/Dts/vison-arm-act-sam-r50-grid8`; data, weights, and experiment reports from `/aidata/Dts/vison-arm`. Source worktree status and HEAD are recorded under `provenance/`.
