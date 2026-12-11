# ACT SAM R50 / Grid8

## 版本内容

ACT CVAE 策略使用 ResNet-50 layer3、8×8 网格和 SAM-style dense Mask 特征，经官方 ACT 风格联合 Transformer 输出动作 chunk。它预测 delta OSC_POSE 动作，推理使用固定潜变量 z=0。`act-sam-r50-grid8` 是历史目录名；后续原生空间版本已采用不同骨干/特征网格。

## 训练入口与复现

入口：`/aidata/Dts/vison-arm-act-sam-r50-grid8/scripts/launch_act_sam_sft.py`，默认只做 10-step smoke。正式复现要用新的 output，先 dry-run，再显式 full：

```bash
cd /aidata/Dts/vison-arm-act-sam-r50-grid8
python scripts/launch_act_sam_sft.py --output /aidata/Dts/vison-arm/outputs/training-runs/act-sam-r50-grid8-repro-NEW --dry-run
python scripts/launch_act_sam_sft.py --output /aidata/Dts/vison-arm/outputs/training-runs/act-sam-r50-grid8-repro-NEW --full
```

历史训练队列与参数：`/aidata/Dts/vison-arm/reports/act-sam-r50-grid8-official-joint-20261128-235401/TRAINING.md`。训练启动器会校验 baseline run、manifest 和 ImageNet 初始化权重；其中路径与 hash 必须有效。

## 数据与代表权重

- 训练 manifest：`/aidata/Dts/vison-arm/outputs/spatial-v2-r50-training-20261120/training-manifest-teacher-normalized.json`
- 训练 run：`/aidata/Dts/vison-arm/outputs/training-runs/act-sam-r50-grid8-official-joint-full-20261129-000224/`
- 最佳固定 200 场景记录：`/aidata/Dts/vison-arm/outputs/act-sam-r50-grid8-fixed200-best47k-20261128-232433/`；checkpoint 以该目录 `status.json` 中指向为准。
- 代码来源快照和 hash 记录在训练 run 的 `code-act-sam-r50-grid8.tar.gz`、`code-files-sha256.json`。

## 文档

- `docs/act-sam-r50-grid8-official-joint.md`（导入的训练说明）
- `reports/act-sam-r50-grid8-official-joint-20261128-235401/TRAINING.md`
- `docs/migration-20261208.md`
