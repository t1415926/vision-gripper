# Spatial 多专家抓取 v2

## 版本内容

数据生成覆盖倾斜、侧向、几何适配、运动拦截四类专家，并保留 300 条旧数据，总目标 12,300 条。专家可以使用仿真目标位姿/速度；这些真值不输入学生策略。记录包括碰撞、可见性、双侧接触和撤去辅助后的物理审计。动态样本是同步仿真，不包含推理等待时继续运动的异步闭环。

## 训练入口与复现

空间数据采集入口：`/aidata/Dts/vison-arm/scripts/collect_spatial_v2.py`；现有完成数据集可直接用于 SFT，不要重复采集。

已记录的 R50/Grid16 SFT 启动命令在：
`/aidata/Dts/vison-arm/reports/sft-spatial16-20261127-124945/full-command.txt`

入口封装：`scripts/launch_spatial16_sft.py`。脚本默认是 10-step smoke；完整 50k 必须显式加 `--full`，并指定新的输出路径，例如：

```bash
cd /aidata/Dts/vison-arm
python scripts/launch_spatial16_sft.py --output /aidata/Dts/vison-arm/outputs/training-runs/spatial16-repro-NEW --dry-run
python scripts/launch_spatial16_sft.py --output /aidata/Dts/vison-arm/outputs/training-runs/spatial16-repro-NEW --full
```

正式运行前需要检查脚本配置里绑定的 manifest 和 baseline run；这条复现命令与历史的 12,300 条数据训练不完全等价时，应先把 `configs/sft/spatial16-resnet50.json` 指向目标数据版本。

## 数据与代表权重

- 空间多专家数据集：`/aidata/Dts/vison-arm/outputs/spatial-v2-dataset-12300-20261117/`
- 实际 R50 训练 manifest：`/aidata/Dts/vison-arm/outputs/spatial-v2-r50-training-20261120/`
- R50 训练输出：`/aidata/Dts/vison-arm/outputs/training-runs/spatial-v2-resnet50-20261120/`
- R50 代表 checkpoint：检查该 run 的 `latest.json`、`best.json` 和对应 `checkpoints/`；避免把 11 月 17 日 Grid16 SFT 和 11 月 20 日 R50 训练当成同一 run。
- 验收/过程记录：`outputs/spatial-v2-r50-success-eval-20261120/report.md`。

## 文档

- `docs/spatial-multi-expert-v2.md`
- `docs/sft-spatial16-resnet50.md`
- `docs/spatial-rl-posttraining.md`
