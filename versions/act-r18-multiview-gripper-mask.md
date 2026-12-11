# ACT R18 Multiview + Gripper Mask

## 版本内容与状态

该实验把 early-close 样本扩展为 8 个腕部视角，并新增夹爪可见部分的 sidecar mask；同一源轨迹的八个视角留在同一个 split，防止视角泄漏。ACT 加入相机外参/视角 anchor 条件，并训练夹爪 Mask 分支。数据生成已完成：八视角 12,296 episodes；gripper-mask sidecar 覆盖 1,537 条源轨迹，0 errors。

最新四卡训练 run 为 `act-r18-multiview-anchor-gripper-mask-v1-4gpu-20261211`，只看到 80k checkpoint，日志以 SIGTERM 结束；没有已确认的完成训练或固定场景闭环结果。不要将该 checkpoint 标成最终模型。

## 训练入口与复现

底层入口：`/aidata/Dts/vison-arm-act-sam-r50-grid8/scripts/launch_wrist_training.sh`，参数定义见 `vision_arm/act_sam/training.py` 与 `parallel_training.py`。该 run 的完整参数在 `outputs/training-runs/act-r18-multiview-anchor-gripper-mask-v1-4gpu-20261211/run.json`。以下是对应配置的启动形式，使用新输出路径；先核对 manifest 和 GPU 可用性：

```bash
cd /aidata/Dts/vison-arm-act-sam-r50-grid8
env NPROC=4 CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=2 \
  scripts/launch_wrist_training.sh \
  --policy-type act_sam \
  --manifest /aidata/Dts/vison-arm/outputs/multiview-earlyclose-anchor-v2-20261210/training-manifest-gripper-mask-v1.json \
  --output /aidata/Dts/vison-arm/outputs/training-runs/act-r18-multiview-gripper-mask-repro-NEW \
  --act-native-spatial --act-gripper-mask --act-image-size 480 640 \
  --act-fusion-type official_joint --latent-kl-weight 10 \
  --teacher-checkpoint /aidata/Dts/vison-arm/outputs/training-runs/wrist-smolvla-sam-dense-v1/checkpoints/step-00030000 \
  --vision-backend resnet50 --resnet-variant resnet18 --resnet-feature-stage layer4 \
  --resnet-pretrained --vision-input-normalization imagenet --mask-fusion-type sam_dense \
  --mask-in-chans 16 --steps 400000 --batch-size 2 --act-training-replicas 1 \
  --chunk-size 20 --n-action-steps 5 --workers 2 --max-open-files 8 \
  --lr 0.0001 --backbone-lr 0.00001 --weight-decay 1e-10 --warmup-steps 1000 \
  --min-lr-ratio 0.025 --grad-clip 10 --precision bf16 --seed 42 \
  --log-every 10 --eval-every 10000 --save-every 10000 \
  --val-max-samples 4096 --action-eval-samples 512
```

该 run 使用 4 个 DDP rank、每卡 batch 2、global batch 8；训练历史目录不能作为新实验的 `--output`。数据重建报告分别在 `outputs/multiview-earlyclose-v1-20261209/README.md` 与 sidecar 目录的 `status.json`。

主要参数：R18 layer4、480×640、native spatial、official joint、chunk 20、执行 5 步、KL 10、4 GPU、每卡 batch 2、global batch 8、400k 目标步数、fresh init。当前保存至 80k，训练进程已退出。

## 数据与代表权重

- 原始 early-close 数据：`/aidata/Dts/vison-arm/outputs/early-close-dataset-v1-20261202/`
- 八视角数据：`/aidata/Dts/vison-arm/outputs/multiview-earlyclose-v1-20261209/`
- 锚定视角 manifest：`/aidata/Dts/vison-arm/outputs/multiview-earlyclose-anchor-v2-20261210/training-manifest-multiview-anchor-v2.json`
- 夹爪 Mask manifest：`/aidata/Dts/vison-arm/outputs/multiview-earlyclose-anchor-v2-20261210/training-manifest-gripper-mask-v1.json`
- sidecar mask：`/aidata/Dts/vison-arm/outputs/gripper-mask-sidecar-v1-20261210/`
- 最新非最终 checkpoint：`/aidata/Dts/vison-arm/outputs/training-runs/act-r18-multiview-anchor-gripper-mask-v1-4gpu-20261211/checkpoints/step-00080000/`

## 文档

- `docs/multiview-earlyclose-v1.md`
- `docs/act-experiments-and-data-quality-20261206.md`
- `docs/migration-20261208.md`
