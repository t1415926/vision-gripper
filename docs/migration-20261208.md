# 项目迁移 Prompt（2026-12-08）

下面代码块中的内容可直接交给新环境中的开发代理。目标主机、目标目录和硬件型号尚未指定；先迁移并复现现有仿真/推理，再单独适配真实设备。本文件描述当前实际实现，不把旧π₀.₅部署文档当作ACT接口。

```text
请迁移并接手本项目。先检查源端和目标端资源，再完成代码、权重、运行环境和接口契约迁移，提供可复现的验收结果。不要自动开始新训练、改模型结构或执行真实机械臂运动。

一、源端与代码事实

SSH：本机已配置别名 ai-lab。
实际ACT代码源：/aidata/Dts/vison-arm-act-sam-r50-grid8
共享数据与输出：/aidata/Dts/vison-arm
源Python：/home/Dts/.conda/envs/Dts/bin/python
分支：codex/act-sam-resnet50-baseline
已提交HEAD：d36ac50d5d7cf594c9c0fbe423dbba266aaea946
注意：分支名称中的resnet50/grid8是历史名称，不代表当前模型。工作目录包含未提交更改与未跟踪文件，不能只clone该commit，也不能只复制本地旧目录。本地/home/dtc/文档/ChatGPT/vison-arm目前没有当前vision_arm/act_sam目录。

源目录中的outputs、third_party、.local均为指向/aidata/Dts/vison-arm对应目录的符号链接。Git worktree的.git也可能引用源仓库。迁移时逐项检查readlink/真实路径：保留代码工作区快照及必要Git历史，单独搬运依赖和选定数据，重新建立目标端链接。不要仅复制悬空链接，不要无差别解引用整个outputs造成巨量复制。迁移不删除源文件，不覆盖已有目标项目。

源快照证据：/aidata/Dts/vison-arm/reports/migration-20261208/
- source-inventory.json：环境版本、关键代码和330k权重文件SHA256。
- requirements-source-freeze.txt：源pip freeze，仅用于重建参考。
- git-status.txt：已记录工作区状态。
本地也有reports/migration-20261208/对应文件。复制前后重新生成全量迁移清单与校验和，原记录只覆盖关键文件，并非全部依赖。

二、优先阅读的实现文件（相对实际ACT代码源）

模型：
- vision_arm/act_sam/configuration.py：ACTSamConfig及有效配置分支。
- vision_arm/act_sam/modeling.py：ACTSamPolicy、ACTSamModel、NativeResNetSpatialEncoder、OfficialJointACTHead。
- vision_arm/act_sam/official_transformer.py：官方ACT风格联合Transformer。
- vision_arm/smolvla/spatial_mask.py：SamStyleMaskFusion。
- vision_arm/vision_mask_flow/{configuration.py,modeling.py,processor.py}：继承的配置、加载和预处理依赖，不能因当前不使用Flow就删除。
- vision_arm/act_sam/{ACT_LICENSE,DETR_LICENSE}：保留来源许可证。

接口与仿真：
- vision_arm/act_sam/adapter.py：ACTSamAdapter；predict、executed_action、verify_execution。
- vision_arm/validation/adapters.py：Observation、ACTION和基础加载器。
- vision_arm/sim.py：LiberoSim、Action、StepResult、控制器核验。
- vision_arm/validation/backends.py：GraspBackend、观测拼接和Mask来源。
- vision_arm/rl/{env.py,single_grasp.py}：闭环执行、单次抓取锁定和终止逻辑。
- vision_arm/data_generation/{scene.py,suspension_evaluator.py}：场景与抓取物理判定。

训练与专家：
- vision_arm/act_sam/{training.py,parallel_training.py,ablation_data.py}
- vision_arm/training/wrist_trainer.py
- vision_arm/data_generation/experts/spatial_grasp.py
- vision_arm/data_generation/spatial_geometry.py：grasp_frame
实际本轮训练入口/参数在共享reports/act-earlyclose-delta10-300k-20261203/的trainer.py、train_entry.py、settings.json、continue400k.py；这些报告脚本也必须迁移。

三、模型结构与实际预处理

当前是ACT CVAE，不是Flow Matching：
RGB -> ResNet18完整layer4 -> 512通道15×20特征
-> 1×1 Conv投影512到960
-> 现有SAM风格dense Mask编码与融合（宽度960）
-> Linear 960到512
-> 视觉300 token＋状态token＋潜变量token联合Transformer Encoder
-> 20个可学习动作query经Decoder并行生成20×7动作。

参数：official_joint；act_native_spatial=true；encoder4层；decoder7层；hidden512；heads8；FFN3200；posterior4层；latent32；dropout0.1；KL权重10。
训练posterior读取当前状态与专家动作块，推理固定z=0；一次动作生成前向，无10步积分。背景视觉token保留，不用Mask删掉背景token。Mask是已有dense编码分支，不是自动运行完整SAM分割大模型。

输入接口：
- 腕部RGB uint8 [256,256,3]，RGB通道序。
- 目标Mask uint8 [256,256]，值为0/1，与RGB逐像素对齐。
- state float32 [9] = 7个机械臂joint_pos，随后2个gripper_qpos；不包含eef_pos，不可换成7维末端位姿。
- 输入有instruction字段，但当前策略不使用文本条件。
- 当前Mask来自仿真实例分割真值。实机Mask分割/目标选择不是已完成能力，需要另外接入并验证，不能假定SAM风格融合自带分割器。

图像在进入模型前已做显示方向的垂直翻转（vertical_flip_only）；禁止重复翻转。prepare_observation将256×256直接双线性缩放为480×640，Mask用nearest同步缩放，当前实现不是等比例补边（尽管配置字段叫resize_imgs_with_padding）。随后按实际代码处理值域和ImageNet归一化，不能再在外部重复标准化。

输入state与输出action使用checkpoint里的MEAN_STD统计；不能重新估计或换统计文件。
config中vision_backend=resnet50、vision_grid_size=8、num_steps=10、旧teacher provenance、pretrained_path为历史兼容字段。实际由resnet_variant=resnet18、act_native_spatial=true、official_joint选择运行分支；以构造代码和张量形状为准，不要根据旧字段“修正”为R50/grid8/Flow。

四、权重与附带资产

训练run根：
/aidata/Dts/vison-arm/outputs/training-runs/act-r18-earlyclose-delta10-300k-20261203

优先迁移：
- checkpoints/step-00330000：综合候选，稳定抓取195/200=97.5%、严格任务182/200=91%、搬运186/200=93%。
- checkpoints/step-00240000：夹爪外观实验和配对回放的固定基准，必须保留。
可选对照：step-00310000（搬运187/200=93.5%）、step-00340000、step-00370000（均稳定抓取97.5%）。
需要继续训练时另迁移step-00400000的完整训练状态；400k本身未做200组闭环评测，不要赋予其其他候选的成绩。

每个checkpoint完整复制：
config.json、model.safetensors、normalization_stats.pt、policy_preprocessor.json、policy_postprocessor.json、所有processor safetensors、COMPLETE；继续训练还必须trainer_state.pt及采样/优化器等实际状态。330k model约323MiB、trainer_state约646MiB，实际以文件清单为准。

重要隐式依赖：基础adapter.load读取 cp.parent.parent/manifest.json。因此推荐保留 <run>/checkpoints/step-XXXXXXXX 布局并复制run根manifest.json；只复制checkpoint目录会加载失败。推理不必复制manifest引用的全部HDF5，但训练/数据检查必须迁移这些真实数据或明确映射路径。加载保存的ACT权重不需要旧teacher或ImageNet缓存；从头初始化/重新训练才可能需要它们。

旧teacher参考（仅重建初始化时）：
/aidata/Dts/vison-arm/outputs/training-runs/wrist-smolvla-sam-dense-v1/checkpoints/step-00030000
R18初始化缓存：/home/Dts/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth

五、机械臂与夹爪执行契约

当前已验证的是Panda＋LIBERO/robosuite仿真接口，不是某真实机械臂厂商SDK。目标若是真机，必须新增适配器，先明确机械臂型号、关节顺序与零位、相机内外参、夹爪型号和通信协议。

delta模型的反归一化输出：[20,7]，每行
[dx,dy,dz,rx,ry,rz,gripper]。
- 前6维是归一化OSC_POSE增量，不是绝对位置，也不是关节目标角。
- 控制参考为当前基座坐标系；现有兼容检验要求base/world方向满足实现中的条件，旋转基座不可直接恒等套用。
- 控制器平移output范围±0.05m，旋转output范围±0.5rad；旋转分量为轴角增量表示，不是绝对欧拉角。不要自行改成另一个旋转组合或坐标变换。
- ACTSamAdapter.executed_action当前对delta七维clip到[-1,1]；不要只看严格sim.step接口而忽略adapter实际执行层。
- 夹爪-1张开、+1闭合；PandaGripper按符号执行，0保留底层目标，不是急停/实际开口锁定。连续值不是毫米开口。
- 物理状态gripper_qpos为两指关节位置，单位米；迁移到单指宽度反馈需要明确映射，不能用一个开闭位替代训练输入。
- 每20Hz控制步执行一行；只执行预测块前5步，之后读取新观测重新预测，余下15步丢弃；无temporal ensemble。
- 单次抓取评测可能包含首次闭合后锁闭和抓取失败终止规则，以single_grasp配置和代码为准；这是执行逻辑的一部分。
- 模拟20Hz是仿真时间，不保证墙钟实时20Hz。记录推理与控制延迟；不要把慢推理掩盖为已达实时。

absolute_world_pose是其他实验分支，不用于上述delta权重；相关代码在act_sam/absolute_actions.py，不能混用。现有远程π₀.₅ HTTP服务、8维末端状态、180度图像旋转和Orin路径也不是当前ACT契约。若需ACT远程服务，应显式实现/验证，而非直接复用π₀.₅协议适配逻辑。

六、最小ACT推理示例

从迁移后的代码根运行，正确设置LeRobot源码路径：

from vision_arm.act_sam.adapter import ACTSamAdapter
from vision_arm.validation.adapters import Observation
import numpy as np
adapter = ACTSamAdapter()
adapter.load({'checkpoint': '<run>/checkpoints/step-00330000',
              'device': 'cuda:0', 'num_steps': 1})
obs = Observation(rgb=rgb_uint8, mask=mask_uint8,
                  state=np.concatenate([joint_pos7, gripper_qpos2]).astype(np.float32),
                  instruction='', step=0, sim_time=0.)
chunk, timing = adapter.predict(obs, seed=42)
# chunk为反归一化环境动作，形状(20,7)。执行必须经过原执行适配与控制器检查。
# 合成输入只用于接口冒烟；正式一致性验收使用真实HDF5记录。
adapter.close()

七、依赖与数据迁移范围

源运行时：Python3.11.18、torch2.6.0+cu126、torchvision0.21.0+cu126、mujoco3.3.0、robosuite1.5.2、numpy1.26.4、h5py3.16.0、safetensors0.8.0、transformers5.5.4、accelerate1.15.0。
LeRobot固定源码：.local/smolvla-deps/lerobot-9f45b7b37cc4b33f8ecdb503aa4d209370bd528d/src。
还要盘点third_party/LIBERO、LIBERO-PRO及其资产、注册、.local配置、mesh绝对路径与EGL依赖。源码中可能有本地改动；不能仅pip安装同名包替代。按目标CUDA/架构选择兼容torch构建，不盲目复制conda目录或将pip freeze当跨平台锁文件。

推理迁移最小集：实际代码及其依赖源码、所选checkpoint＋run manifest、配置/归一化与测试输入。
仿真评测另需：仿真代码/资产、固定200场景、原始评测配置、抓取复核脚本、baseline逐例结果。
继续训练/修专家另需：完整混合训练数据、采样清单、训练报告脚本、优化器状态和初始化资产。

训练数据清单：
/aidata/Dts/vison-arm/outputs/early-close-dataset-v1-20261202/training-manifest-early-close-v1.json
SHA256 fd038197c1ae85d0fbfcba2e6aaa3c5fe217bc34c0dd3c3c8723df41d867dc5d
train9857=1561重新生成＋8296保留原轨迹，val1171/test1272。清单含多个根目录的绝对HDF5路径；不能只复制regenerated。扫描manifest逐项收集真实文件并做映射，保留原清单作为来源证据，记录新清单SHA256。

八、评测复现和当前研究上下文

共享报告根：/aidata/Dts/vison-arm/reports/
- act-earlyclose-delta10-300k-20261203/evaluations/step-00240000：原版A评测与动作记录。
- act-earlyclose-delta10-300k-20261203/eval-top5-300k-to400k：区间Top5评测。
- act-earlyclose-delta10-300k-20261203/{evaluate.py,continue400k.py,grasp_audit.py}：固定200评测和修正抓取判定。
- gripper-visual-eval-20261206：C/D/E仅可见外形改动、执行注入代码及完整结果。
- gripper-paired-videos-20261206：成功与退化配对回放，16视频。
- train-geometry-tilted40-20261206：geometry/tilted各20条训练示教抽样。
- 原固定场景在outputs/expert-locked-fixed200-20261127-122143/cases.json；脚本还依赖outputs/sft-spatial16-evaluation-cases-20261127-124945/{cases.json,provenance.json}，迁移时完整追踪脚本依赖，不只复制一个cases文件。
- 文档：docs/act-experiments-and-data-quality-20261206.md（本地）；远端副本reports/act-experiments-and-data-quality-20261206.md。

240k仅外观改变后：A稳定抓取96%、C88.5%、D89%、E87.5%；geometry/tilted退化集中，不能据此断言实际新夹爪机械性能差。
用户已观察训练示教可能有绕路与额外末端旋转，怀疑专家抓取位姿选择；尚未证实根因、修改专家或执行RL。后续重点检查对称等价姿态选择、姿态分支连续性与必要避障，不把所有旋转视为坏数据。

九、迁移验收及交付

1. 输出源/目标路径映射、迁移范围、磁盘估算、依赖版本、未提交源码快照与完整文件SHA256；保留源。
2. 无悬空链接，依赖与仿真mesh路径可解析。旧provenance路径可作为历史保留，但运行时路径必须正确；不要把历史来源路径误当运行依赖全部重写。
3. 用同一HDF5观测与同checkpoint在源/目标各推理：核对预处理形状、Mask对齐、9维状态顺序、归一化、20×7输出，报告最大/均值误差与耗时。BF16跨GPU差异如实记录，不设未经测量的“一致”结论。
4. 分别核验±XYZ、旋转方向和夹爪符号、前5步执行/重规划；先仿真，真实设备运动需单独明确授权。
5. 小规模确定性场景冒烟后再复现200组；同时报告稳定抓取、原严格任务、搬运35mm、异常和抓后脱落。稳定抓取规则：正确目标、双侧闭合、无辅助、稳定≥0.4秒；unknown不偷偷剔除。
6. 输出目标环境README、推理/评测启动命令、日志和迁移差异；明确实测与未验收项。暂不重新训练或改变模型输入、控制语义和数据质量策略。
```
