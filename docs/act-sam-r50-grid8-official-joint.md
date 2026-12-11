# 官方 ACT 联合融合 + SAM 风格 Mask：训练与队列

已在远端当前分支 `codex/act-sam-resnet50-baseline` 修改并启动。工作目录：`/aidata/Dts/vison-arm-act-sam-r50-grid8`。

## 当前状态

核对时 ResNet50 已记录到第 130 / 50,000 步，TensorBoard 的 action L1 为 0.6061；仍处于训练早期，不能据此判断最终效果。ResNet18 已排队，待 ResNet50 正常退出且存在第 50,000 步 COMPLETE 检查点后自动启动。队列独立于 SSH 会话运行，监督进程 PID 51557。

两轮均使用四卡、每卡 batch 8、全局 batch 32、BF16、seed 42，各训练 50,000 optimizer steps；每卡 4 个数据读取 worker、OMP 线程数 2。两轮均从 ImageNet 视觉骨干和已有教师 Mask 初始化，其余新模块重新初始化，不恢复旧 ACT 或冒烟训练状态。数据划分、归一化、动作语义与旧实验保持一致。

## 模型

- R50：保留 ResNet50 layer3 和 8×8 池化；视觉 token 与现有 960 维 SAM 风格稠密 Mask 特征相加，再共享投影到 512 维。
- 将 z、当前状态与视觉 token 输入官方 ACT 风格联合 Transformer encoder（4 层），由 7 层 decoder 的 50 个动作查询输出动作块；使用最终 decoder 层。CVAE 潜变量维度 32，推理 z=0。
- 保留旧实验的有效位置归一化 L1 + 10×KL，以比较融合路径影响；并非完整逐项复刻官方训练配置。
- R18：使用 torchvision 完整 ResNet18 layer4，池化至 8×8，再接相同 Mask 和 ACT 联合融合路径。ImageNet1K V1 权重已缓存校验。
- R50 总参数 82,491,091；R18 总参数 84,632,787。由于前者截取 layer3、后者使用完整 layer4，此处 R18 参数量并不更少。
- 旧配置默认走 legacy_condition，实际旧 ACT 第 47,000 步权重已严格加载验证。

## 验证

20 项回归测试通过（ACT 7、wrist 8、Flow 5）。两版四卡各完成 10 步冒烟训练，保存完整检查点与四 rank RNG 状态；各完成 20 控制步闭环冒烟，物理审计通过且错误数为 0。冒烟不代表任务成功率结论。

队列固定配置与源码哈希；若 R50 失败或源码变化，R18 不会自动接续，以免混用实验版本。启动核对与测试日志保存在本目录 evidence/，源码副本保存在 source/。

## 输出与查看

TensorBoard：http://127.0.0.1:16026/?darkMode=true#scalars

同屏包含 Flow_R50_grid8_baseline、ACT_A_R50_grid8、新 ACT_OfficialJoint_SAM_R50_grid8。ACT_OfficialJoint_SAM_R18_grid8 已配置，将在队列启动并产生事件后出现。

远端报告目录：`/aidata/Dts/vison-arm/reports/act-sam-r50-grid8-official-joint-20261128-235401`。
其中 `queue-state.json` 为实时队列状态，`queue.log` 为监督日志，`full-r50.log` / `full-r18.log` 为训练日志。本地 evidence/ 是核对时快照。

正式训练输出（共同前缀 `/aidata/Dts/vison-arm/outputs/training-runs/`）：

- `act-sam-r50-grid8-official-joint-full-20261129-000224`
- `act-sam-r18-grid8-official-joint-full-20261129-000224`（待启动创建）

之前的训练记录、检查点与固定 200 组评估均保留。早期速度受数据读取影响，目前不估算完成时间。
