# ResNet-50 Flow 动态基线

## 版本内容

Vision-only Flow 策略使用 ImageNet V2 ResNet-50 layer3，8×8 视觉网格，SAM-style dense mask 融合。静态与动态数据混合训练；动态速度组分别采样。该版本是项目的强动态抓取基线，不是后续 ACT 模型。

## 训练入口与复现

当时的实际启动命令保存在：
`/aidata/Dts/vison-arm/outputs/training-runs/vision-resnet50-static-dynamic-sampled-formal-50k-20261111-192810/launch-command.txt`

入口脚本：`/aidata/Dts/vison-arm/outputs/training-prepared/static-dynamic-sampled-20261111-192810/train_mixed.py`，由 `torch.distributed.run` 启动。原命令使用两进程、50k optimizer steps、BF16、有效 batch 32、ResNet-50 layer3/Grid8、chunk 50、执行 5 步后重规划。原样重放会写回历史输出目录；复现时应复制命令并指定新的 `--output`，保持 manifest 与 teacher checkpoint 不变。

主要配置：`launch-command.txt`、训练目录 `EXPERIMENT.md`、`run.json` 与 manifest。

## 数据与代表权重

- 训练数据/manifest：`/aidata/Dts/vison-arm/outputs/training-prepared/static-dynamic-sampled-20261111-192810/manifest.json`
- 训练输出：`/aidata/Dts/vison-arm/outputs/training-runs/vision-resnet50-static-dynamic-sampled-formal-50k-20261111-192810/`
- 代表 checkpoint：上述目录的 `checkpoints/step-00050000/`，以 `COMPLETE` 与 run 元数据确认实际可加载。
- 结果：动态验证 702/719 (97.64%)；这是同步仿真验证，不证明推理期间物理不停步的实时追踪。

## 文档

- `docs/experiment-progress-20261113.md`
- `docs/vision-mask-flow.md`
- `docs/vision-mask-flow-validation.md`
