# ACT SAM R50 / Grid8

## 版本内容与状态

ACT CVAE 策略使用 ResNet-50 layer3、8×8 网格和 SAM-style dense Mask 特征，经官方 ACT 风格联合 Transformer 输出动作 chunk。它预测 delta OSC_POSE 动作，推理使用固定潜变量 z=0。`act-sam-r50-grid8` 是此实现阶段的名称；交付审查记录显示正式训练、完整 DDP smoke 和闭环评测未运行，不能把其他目录的固定 200 组结果归给此版本。

## 训练入口与复现

入口：`/aidata/Dts/vison-arm-act-sam-r50-grid8/scripts/launch_act_sam_sft.py`，默认只做 10-step smoke。正式复现要用新的 output，先 dry-run，再显式 full：

```bash
cd /aidata/Dts/vison-arm-act-sam-r50-grid8
python scripts/launch_act_sam_sft.py --output /aidata/Dts/vison-arm/outputs/training-runs/act-sam-r50-grid8-repro-NEW --dry-run
python scripts/launch_act_sam_sft.py --output /aidata/Dts/vison-arm/outputs/training-runs/act-sam-r50-grid8-repro-NEW --full
```

历史训练队列与参数：`/aidata/Dts/vison-arm/reports/act-sam-r50-grid8-official-joint-20261128-235401/TRAINING.md`。训练启动器会校验 baseline run、manifest 和 ImageNet 初始化权重；其中路径与 hash 必须有效。

## 数据与权重

- 训练 manifest：`/aidata/Dts/vison-arm/outputs/spatial-v2-r50-training-20261120/training-manifest-teacher-normalized.json`
- 数据 manifest：空间 v2 R50 teacher-normalized manifest，路径见上。
- 该精确 Grid8 + official joint 配置仅有 10-step smoke 权重：`/aidata/Dts/vison-arm/outputs/training-runs/act-sam-r50-grid8-official-joint-smoke-20261128-235452/checkpoints/step-00000010/`。
- 可训练完成的后续 R50 对照改为 native 15×20 空间特征（不是 Grid8）：`/aidata/Dts/vison-arm/outputs/training-runs/act-sam-r50-native-official-joint-full-20261129-002227/`，最新 50k；固定场景最佳候选另在 `outputs/act-sam-r50-native-fixed200-best35500-20261129-104735/`，按其 provenance/status 核对具体 checkpoint。
- 代码来源快照和 hash 记录在训练 run 的 `code-act-sam-r50-grid8.tar.gz`、`code-files-sha256.json`。

## 文档

- `docs/act-sam-r50-grid8-official-joint.md`（导入的训练说明）
- `reports/act-sam-r50-grid8-official-joint-20261128-235401/TRAINING.md`
- `/aidata/Dts/act-sam-r50-grid8-delivery-20261128-1630/REPORT.md`（交付与未验收项）
- `docs/migration-20261208.md`
