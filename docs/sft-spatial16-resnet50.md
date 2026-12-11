# ResNet50 Spatial16 SFT 准备与 smoke 验收

2026-11-27（Asia/Shanghai），远端 `ai-lab:/aidata/Dts/vison-arm`，分支 `codex/sft-spatial16-resnet50`。仅完成短测；**全量 SFT、完整物理评测均未启动，没有进行 RL**。

通过原 SSH 别名连接，沿用用户名、密钥和主机密钥校验，未修改 SSH/DNS 或重启服务。未找到适用 AGENTS.md；参考现有代码、测试、训练与评测文档。没有提交或丢弃原工作区修改，没有删除/覆盖已有数据、模型或实验结果。

## 结构核实与修改

原始数据为 RGB `[B,3,256,256]`、Mask `[B,1,256,256]`，原始图像处理为 `vertical_flip_only`。策略内 RGB 双线性放大到 512×512，Mask 最近邻同几何放大；非正方形输入共同在左/上补齐。RGB 先转 [-1,1]，ImageNet 模式再转换到 [0,1] 并使用原 ImageNet mean/std。256→512 不增加传感器信息。

| 路径/节点 | 原 8×8 | 新 16×16 |
|---|---|---|
| RGB conv1，7×7 stride2 | `[B,64,256,256]` | 相同 |
| RGB maxpool，3×3 stride2 | `[B,64,128,128]` | 相同 |
| layer1，3 个 bottleneck | `[B,256,128,128]` | 相同 |
| layer2，首 bottleneck 的 conv2 stride2 | `[B,512,64,64]` | 相同 |
| layer3，首 bottleneck 的 conv2 stride2 | `[B,1024,32,32]` | 相同 |
| RGB adaptive average pool | 32→8，汇聚 4×4 layer3 单元 | 32→16，汇聚 2×2 layer3 单元 |
| RGB 行优先 flatten、Linear(1024,960) | `[B,64,960]` | `[B,256,960]` |
| Mask area resize，进入学习编码前 | 512→32 | 512→64 |
| Mask Conv2d(1,4,k2,s2) + LN2d + GELU | `[B,4,16,16]` | `[B,4,32,32]` |
| Mask Conv2d(4,16,k2,s2) + LN2d + GELU | `[B,16,8,8]` | `[B,16,16,16]` |
| Mask Conv2d(16,960,k1)、行优先 flatten | `[B,64,960]` | `[B,256,960]` |
| 加法融合 RGB + dense Mask，乘 sqrt(960) | `[B,64,960]` | `[B,256,960]` |
| condition encoder，投影384维、加1个state token | `[B,65,384]` | `[B,257,384]` |
| condition attention/padding mask | `[65,65]` / `[B,65]` | `[257,257]` / `[B,257]` |
| 每个动作专家层的 prefix K/V | `[B,65,5,64]` | `[B,257,5,64]` |
| Flow 输入/hidden/输出 | `[B,50,32]` / `[B,50,720]` / `[B,50,7]` | 相同 |

ResNet 的 layer4、全局 avgpool 和 fc 原已替换 Identity，本轮保留。保留16层、交替自注意力/交叉注意力的原 Flow 动作专家，chunk=50、每次最多执行5步、10次 Euler、状态9维和动作7维及其原归一化、OSC_POSE delta/base 执行语义。

RGB/Mask 使用相同输入几何、目标网格和 `(y,x)` 行优先顺序后逐位置相加；不移除 RGB 背景。有效空 Mask 保持零提示。位置编码从实际网格生成固定二维 sin/cos；state 独立位置参数；KV RoPE 使用实际 prefix 长度，动作绝对位置相应从65改为257。attention mask、reshape 和KV长度均动态构建，无需扩展 learned position 参数。参数总数仍为 121,206,444。

新增网格16只允许 ResNet backend；默认8仍保留。新表示直接池化 layer3 的32×32特征，未对8×8结果做插值。新增防护拒绝将更小的 backbone 特征上采样成目标网格。checkpoint 配置序列化已有 vision_grid_size，加载坚持严格逐键/逐形状检查，并拒绝调用方配置网格不一致。

**仍有不可逆瓶颈：** Mask 在学习编码前即进行 area resize。16网格保留到64×64的占用分布，比原32×32更细，但相同64×64占用统计下的内部边界、细杆和亚单元位置差异仍不能恢复；随后 stride2 卷积、LN及非线性也不保证可逆。RGB 的 stride16 backbone 与池化仍有信息损失和重叠感受野。网格单元的名义输入跨度不等于定位误差，不能据此推导厘米级精度。

condition 全注意力矩阵元素数比为 `257²/65²≈15.63`；动作交叉注意力键长度比 `257/65≈3.95`；带动作自注意力为 `(257+50)/(65+50)≈2.67`。ResNet计算基本不变，不能将整模型显存/算力简单按4倍或16倍估计。

## 初始化、数据与公平对照

对应专家为 `outputs/training-runs/spatial-v2-resnet50-20261120/checkpoints/step-00050000`，仅用于兼容测试和未来闭环基线，**不作为新 SFT 起点**。

原 `run.json` 显示：ImageNet ResNet50 可训练，原 SAM-dense teacher 的 Mask/state/action 模块迁移，condition encoder/KV adapters 新初始化。沿用相同 teacher：`outputs/training-runs/wrist-smolvla-sam-dense-v1/checkpoints/step-00030000`；不是将所有权重随机初始化，也不是从ResNet/RL checkpoint接续优化器。teacher来源、复制/新增/丢弃逐键清单和哈希见 smoke `migration_report.json`。

ResNet 初始化为 torchvision `IMAGENET1K_V2`，缓存 `/home/Dts/.cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth`，SHA256 `11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca`。启动器校验缓存、baseline run 和数据manifest哈希。

数据：`outputs/spatial-v2-r50-training-20261120/training-manifest-teacher-normalized.json`，SHA256 `0c5de00c9399d6eba58271bedd990cf4f6920204251c64058192a7e57cc08780`。训练/验证/测试：9857/1171/1272轨迹，1,288,603/152,552/165,831帧。train/val/test分组互斥，固定200场景均在test，无训练交叉。本轮另外冻结了200个尚未运行的新种子场景，每组从 index=202611270 开始，独立生成robot/object随机流；排除训练分组及固定集分组，仅保留test分组，每类50条。数据完整性检查覆盖所有轨迹尺寸与mtime以及manifest哈希，未重新读取全部图像blob计算全文件哈希；原收集审计仍为基础证据。

| 设置 | 原基线 | 新正式 SFT | 本次 smoke |
|---|---|---|---|
| 最终网格 | 8 | 16 | 16 |
| 初始化、manifest及split、处理、loss | 原始设置 | 相同 | 相同 |
| 卡数 / microbatch / 累积 / 全局batch | 4 / 8 / 1 / 32 | 相同 | 相同 |
| seed / BF16 / workers每卡 | 42 / BF16 / 2 | 相同 | 相同 |
| optimizer总步数、LR schedule预算 | 50,000 | 相同，step0起 | 相同schedule，第10步停止 |
| AdamW LR / backbone LR | 1e-4 / 1e-5 | 相同 | 相同warmup |
| warmup / min LR ratio / clip | 1000 / .025 / 10 | 相同 | 相同 |
| weight decay / chunk /执行长度 | 1e-10 / 50 / 5 | 相同 | 相同 |
| log / eval / save间隔 | 10 / 500 / 1000 | 相同 | 1 / 10 / 10 |
| val帧数 / sampled-action帧数 | 4096 / 64 | 相同 | 64 / 4，限制短测时间 |
| 最佳验证权重 | 原仅记best数值 | 每次改善额外保存完整checkpoint与best.json | 已核验 |

全量与 smoke 分别从原始初始化开始，正式命令不 resume smoke。完整优化器/scheduler/每rank RNG、manifest、run.json、周期checkpoint、最佳验证checkpoint、实际代码tar与哈希均保存。最佳SFT验证loss只用于选择候选，不代表物理效果最好。

## 实测结果

四张A100-PCIE-40GB均与既有任务共享，未终止其他进程。峰值为本进程PyTorch allocated，不是nvidia-smi整卡占用。

| 测量 | micro / 累积 / global | 峰值 allocated | 每步时间 | 吞吐 |
|---|---|---|---|---|
| 8×8 单卡真实数据，4次测量 | 2 / 1 / 2 | 2.731 GiB | 平均0.990s | 2.02样本/s |
| 16×16 单卡真实数据，4次测量 | 2 / 1 / 2 | 2.770 GiB | 平均0.994s | 2.01样本/s |
| 16×16 四卡资源探测，4次测量 | 8 / 1 / 32 | 每rank5.035 GiB，reserved5.178 | 平均0.808s | 39.62样本/s |
| 16×16 四卡真实SFT smoke | 8 / 1 / 32 | 4.577 GiB | 第2–10步平均0.394s | 81.20样本/s |

资源探测重复真实batch、额外逐参数同步检查全部梯度、使用统一LR，排除IO/验证/保存；因此它与生产trainer的吞吐不同，不能作为长期速度保证。真实 smoke 则使用原分组学习率、真实分布式数据流和原scheduler。所有资源探测loss及全部可训练参数梯度均有限，未OOM。保留原DDP配置，不需要梯度累积；如未来共享负载导致OOM，应重新测 micro4×accum2，保持global32，并记录ResNet BatchNorm微批次统计变化，不能声称数值等价。

smoke完成10 optimizer steps，train flow loss=3.6097369，val flow loss=3.2554299（64帧），周期及best均指向step10。warmup第10步主LR=1e-6，backbone=1e-7。优化器所有step计数为10，4份rank RNG齐全，完整checkpoint存在COMPLETE。保存/严格重新加载/再次保存重载后，固定噪声动作 `[1,50,7]` 最大绝对差0且全部有限。TensorBoard训练/验证loss、LR、梯度范数、显存、吞吐等标量均有限并已读回。

原真实8×8专家checkpoint严格加载成功；使用修改前快照中的modeling.py与新实现对同一真实验证样本、相同噪声推理，动作最大绝对差0。8/16双网格测试覆盖layer3尺寸、行序、mask提示和动作变化、非正方形共同padding、梯度、配置保存加载、错误网格拒绝及16网格保留8网格丢失细节。20 passed、1 skipped（CUDA专项默认跳过，但真实GPU前反向/四卡smoke均已执行）。另5项训练/恢复回归测试通过，包含强化的单/双rank训练与resume测试，覆盖“验证改善时不在周期保存点”的最佳checkpoint保存。

既有DDP卷积梯度stride和find_unused_parameters性能提示仍出现，未导致错误。未更改原DDP算法或执行语义。

## 运行与耗时

所有路径均为远端。完整命令已经dry-run解析，精确展开记录于报告目录 `full-command.txt`。**以下正式命令尚未执行，须进一步明确授权。**

```bash
ssh ai-lab
cd /aidata/Dts/vison-arm
/home/Dts/.conda/envs/Dts/bin/python -u scripts/launch_spatial16_sft.py \
  --full --output outputs/training-runs/sft-spatial16-full-20261127-124945
```

可先追加 `--dry-run` 查看全部参数。输出存在即拒绝，不覆盖历史实验；当前full目录尚未创建。根据短测，50k步纯优化约5.5–11.2小时，加入完整4096帧定期验证、动作采样、额外best/周期checkpoint和共享负载波动，暂估 **8–16小时**，需正式启动后按稳定窗口更新估计，非完成时限承诺。

smoke输出：`outputs/training-runs/sft-spatial16-smoke-20261127-124945`。完整checkpoint：其下 `checkpoints/step-00000010`。

远端TensorBoard（命令已提供，未额外启动服务）：

```bash
/home/Dts/.conda/envs/Dts/bin/python -m tensorboard.main \
  --logdir /aidata/Dts/vison-arm/outputs/training-runs \
  --host 127.0.0.1 --port 6016
```

本机另一终端：

```bash
ssh -N -o ExitOnForwardFailure=yes -L 16016:127.0.0.1:6016 ai-lab
```

浏览器访问 `http://127.0.0.1:16016`；已有远端6006服务也可复用。

## 正式训练后的闭环验收

已核实同规则专家记录：`outputs/expert-locked-fixed200-20261127-122143`，原始step50000，无RL参数。固定200场景与原manifest逐项一致，single-grasp-lock-v2、首次闭合锁存、close_timeout1s、contact_confirm.1s、loss_tolerance.15s，20Hz、最多320步、10次Flow积分、每次执行5步、noise_seed=200000+当前step。保留原物理验收阈值、外力/力矩记录和同步仿真设置。

| 分组 | 同规则8×8专家 | Wilson 95% |
|---|---|---|
| 总体 | 140/200，70% | 63.32%–75.93% |
| 倾斜 tilted | 37/50，74% | 60.45%–84.13% |
| 侧向 side | 40/50，80% | 66.96%–88.76% |
| 几何 geometry | 25/50，50% | 36.64%–63.36% |
| 拦截 intercept | 38/50，76% | 62.59%–85.70% |

专家成功回合平均5.097s、101.94步；physical_audit=true，环境错误0，危险碰撞失败1。失败分布：目标越界26、跟踪误差10、失抓1、首次闭合未抓中4、超时16、危险碰撞1、错误目标2。旧136/200采用其他夹爪规则，不能用于本次主比较。另一RL模型也有140/200记录，不能混当原始专家；本报告使用的是上述expert-locked记录。

新增 `scripts/evaluate_spatial_sft.py` 仅调用与专家相同的 `eval_cases` +原Flow adapter，未创建训练优化器/残差策略。已完成CLI与语法检查，**尚未执行完整物理评测**。它保存相同原始逐步物理日志、四组/Wilson/失败类型/成功耗时/审计，按相同case id给出改善与退化数量和清单；环境错误保留在分母、使审计/成功率无效，不能丢弃或替换。

正式训练后从 `best.json` 明确选择checkpoint（也保留末步模型供预先约定对照），将下述`CKPT`设为其绝对路径。不要使用smoke结果宣称收益：

```bash
CKPT=/aidata/Dts/vison-arm/outputs/training-runs/sft-spatial16-full-20261127-124945/checkpoints/step-XXXXXXXX
scripts/sim-python scripts/evaluate_spatial_sft.py --checkpoint "$CKPT" --suite fixed \
  --baseline outputs/expert-locked-fixed200-20261127-122143 \
  --output outputs/sft-spatial16-eval-fixed-UNIQUE
scripts/sim-python scripts/evaluate_spatial_sft.py \
  --checkpoint outputs/training-runs/spatial-v2-resnet50-20261120/checkpoints/step-00050000 \
  --suite fresh --output outputs/sft-spatial16-expert-fresh-UNIQUE
scripts/sim-python scripts/evaluate_spatial_sft.py --checkpoint "$CKPT" --suite fresh \
  --baseline outputs/sft-spatial16-expert-fresh-UNIQUE \
  --output outputs/sft-spatial16-eval-fresh-UNIQUE
```

fresh套件为本轮新冻结、尚未运行或据结果筛选的高索引随机种子200场景，见 `outputs/sft-spatial16-evaluation-cases-20261127-124945/cases.json` 的fresh字段，生成起点index=202611270；与本轮训练分组及原固定集分组不交叉。完整场景、生成器哈希、case文件哈希和选择规则保存在同目录provenance.json。固定集复制同规则专家原始200场景，并检查完全相等；评测入口校验冻结case文件SHA256。新场景可能发生IK/reset失败，必须记录为错误，不能替换或从分母中删除。

本实验检验空间压缩是否构成瓶颈。受原256图像、Mask早期area缩小、ResNet stride/感受野、数据覆盖、动作/控制分辨率及共享负载影响，不能预先保证成功率提升。仅SFT loss下降、单元跨度缩小或smoke可运行均不能作为抓取提升证据；当前新模型的物理成功率与配对改善/退化尚无结果。

## 代码、快照与复现证据

本轮增量修改：

- `vision_arm/vision_mask_flow/configuration.py`：允许ResNet grid8/16，保留默认8与SmolVLM限制。
- `vision_arm/vision_mask_flow/modeling.py`：可配置空间token及拒绝从小特征上采样，其他原始路径保持。
- `vision_arm/training/wrist_trainer.py`：最佳验证完整checkpoint与best.json。
- `tests/test_vision_resnet50_backend.py`、`tests/test_vision_mask_flow_training.py`：双网格、严格重载、细节保持、最佳checkpoint与resume覆盖。
- `configs/sft/spatial16-resnet50.json`：完整正式参数、baseline/data/ImageNet哈希。
- `scripts/launch_spatial16_sft.py`：默认10步smoke；显式full才长训；拒绝覆盖；保存真实脏工作区代码、diff、哈希、包版本和完整命令。
- `scripts/benchmark_spatial16_sft.py`：真实数据有限步单/多卡前反向资源测量。
- `scripts/evaluate_spatial_sft.py`：原物理评测器的SFT-only入口，固定/新种子配对报告。
- `docs/sft-spatial16-resnet50.md`：本报告。

原工作区已存在ResNet backend、初始化迁移、冻结条件编码器、backbone学习率分组、数据生成/仿真/验证/RL等大量已跟踪修改与未跟踪代码。这些不是本轮全新实现；本轮训练依赖其实际文件。原始HEAD为 `d36ac50`，仅Git commit不能重现实验。

原始证据：`reports/sft-spatial16-20261127-124945/` 的 `before-code.tar.gz`（1492文件）、`before.diff`、`before-status.txt`、`before-sha256.json`。最终实际源、仅本轮增量patch与SHA256同目录保存。smoke启动时的实际快照在 `reports/spatial16-launch-20261127-125454-2068566/`，也已复制到smoke输出中的 `code-spatial16.tar.gz` 与 `code-files-sha256.json`；这份快照与之后补充的启动器dry-run/哈希校验、评测入口和文档有明确区分，不冒充同一份代码。

其余证据包括 `data-audit.json`、`bench8-single/`、`bench16-single/`、`bench16-ddp-b8/`、`smoke.log`、`smoke-verification.json`、`legacy-compatibility.json`、`tests-final.log`、`best-checkpoint-tests.log`、`full-command.txt`。
