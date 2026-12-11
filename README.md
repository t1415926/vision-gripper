# vison-grip

`ai-lab:/aidata/Dts/vison-grip` 是 vision-arm 抓取策略实验的版本索引仓库。每个 Git 分支对应一个可复核的实验阶段；分支内包含版本说明、训练配置/入口、数据与代表 checkpoint 路径，以及当时的相关文档。

## 版本分支

| Branch | 版本 | 关键结果/状态 |
|---|---|---|
| `flow-dynamic-v1` | ResNet-50 Flow 静态/动态混合基线 | 动态验证 702/719 (97.64%) |
| `spatial-experts-v2` | 多专家 3D 抓取数据 + spatial SFT | 12,300 条数据集；R50 spatial 训练/验证记录 |
| `act-sam-r50-grid8` | ACT CVAE + SAM-style mask，R50/Grid8 | ACT 50k 迭代及固定场景评测；此名称是历史版本，不代表后续模型 |
| `act-r18-earlyclose` | ACT R18 + early-close 重生成数据 | 400k 更新；330k/340k/370k 稳定抓取 195/200 |
| `act-r18-multiview-gripper-mask` | 八视角 + 相机外参 + 夹爪 Mask | 数据生成完成；最新记录到 80k checkpoint，训练未完成且未见闭环结果 |

切换版本：

```bash
git switch act-r18-earlyclose
```

## 大型资产

训练数据和权重没有复制进 Git。它们仍位于原始实验路径；`ai-lab:/aidata/Dts/vison-grip-assets/` 中的目录链接提供统一入口。路径清单见各分支的 `VERSION.md`，链接状态见该目录的 `ASSETS.md`。

训练脚本通常依赖原项目源码与环境，版本说明中的命令供复现使用。正式启动前先确认 GPU、输出目录和输入 manifest；已有输出目录不可直接覆盖。

## 来源

主代码来源：`/aidata/Dts/vison-arm-act-sam-r50-grid8`。实验数据、报告和权重来源：`/aidata/Dts/vison-arm`。分支内文档标记了历史实验使用的来源目录、配置和未完成项；记录的结果不是对当前代码重新评测的结论。

## 目录布局

- ：保留从 ACT 工作区同步的源码快照（按来源目录分层）；此仓库根目录不包含训练产物。
- ：逐版本实验、启动方式、数据和代表权重说明。
- ：已有项目设计和实验报告。
- ：来源 Git 状态记录。
