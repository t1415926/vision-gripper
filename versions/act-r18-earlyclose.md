# ACT R18 Early-Close

## 版本内容

ACT ResNet-18 + native 15×20 视觉特征、官方联合融合和 SAM-style Mask。动作是 7 维归一化 delta，chunk 20，执行 5 步后重规划，CVAE KL 权重 10。训练集含 1,561 条经物理重生成的 early-close 轨迹和 8,296 条保留轨迹。400k 更新已完成。按验证 MSE 选出的 330k、340k、370k 候选在固定 200 场景上稳定抓取 195/200 (97.5%)；400k 有评测异常，需把 unknown 保留在分母中。

## 训练入口与复现

历史训练代码及配置保存在：
`/aidata/Dts/vison-arm/reports/act-earlyclose-delta10-300k-20261203/`

训练入口为该目录的 `train_entry.py`，训练由 `supervise.py` 按 `settings.json` 协调 smoke、训练和后续评测。历史 supervisor 绑定了既有输出目录，不应原样重复启动。复现时先复制报告目录至新的 experiment id，核验 `settings.json`、checkpoint/manifest 路径并设置全新的 `args.output`，然后在源码仓库 `/aidata/Dts/vison-arm-act-sam-r50-grid8` 下执行：

```bash
cd /aidata/Dts/vison-arm-act-sam-r50-grid8
PYTHONPATH=/aidata/Dts/vison-arm-act-sam-r50-grid8:/aidata/Dts/vison-arm-act-sam-r50-grid8/.local/smolvla-deps/lerobot-9f45b7b37cc4b33f8ecdb503aa4d209370bd528d/src \
  /home/Dts/.conda/envs/Dts/bin/python /path/to/new-report/supervise.py
```

Supervisor 使用 4 GPU / 8 DDP rank；实际超参数以复制后的 `settings.json` 为准。不要把这条历史配置直接指向已完成的 run。

## 数据与代表权重

- 数据 manifest：`/aidata/Dts/vison-arm/outputs/early-close-dataset-v1-20261202/training-manifest-early-close-v1.json`
- 数据集：`/aidata/Dts/vison-arm/outputs/early-close-dataset-v1-20261202/`
- 训练 run：`/aidata/Dts/vison-arm/outputs/training-runs/act-r18-earlyclose-delta10-300k-20261203/`
- 推荐综合候选 checkpoint：`checkpoints/step-00330000/`；240k 是夹爪可见外观配对试验的固定基准，370k 也达到 97.5% 稳定抓取。
- 评测与逐例审核：`/aidata/Dts/vison-arm/reports/act-earlyclose-delta10-300k-20261203/evaluation-results-after400k.json`。

## 文档

- `docs/act-experiments-and-data-quality-20261206.md`
- `docs/act-r18-earlyclose-training.md`
- `docs/migration-20261208.md`
