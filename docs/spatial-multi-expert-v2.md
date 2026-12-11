# 多专家三维抓取采集 v2

最终保留 12,300 条：旧顶部抓取 300；倾斜、侧向、几何适配、运动拦截各 3,000。原数据不删除，仅通过独立入选清单排除另外 10,637 条，避免破坏已存在的数据和实验。

## 四类专家与运动

四类均读取实际目标位姿、速度进行闭环修正，不向学生输入真值。倾斜、侧向、几何适配各含 hover、linear_1/3/5、ellipse_1/3，每条件保留 500 条。运动拦截全部动态，五种动态条件各保留 600 条。配额按通过独立审计的轨迹计数，失败不顶替静态或其他专家配额。每条归属唯一专家，不能重复计数。

倾斜：25–60 度候选接近，保持接近倾角并将夹持轴投影至其垂直平面。侧向：75–85 度候选接近，使用水平侧抓可达工作区。几何适配：沿目标完整三维姿态的主轴选择接近与较窄夹持方向。运动拦截：使用较长速度前馈预测交会位置。四类共享接触后持续修正、真实双侧夹持、撤去全部辅助后的平滑运输验证。机器人自带腕部视角与目标 mask 输入保持不变。

## 独立初始化

两套 SHA256 派生的随机流分别产生：
- 机器人：预定义末端位姿库、位置/朝向扰动、独立 IK 初始关节解；
- 物体：目标位置/三维姿态、目标和干扰物形状组合、轨迹方向、干扰物位置与运动。

机器人 reset 求解不读取目标位置。目标不被摆放到固定的机器人相对偏移。独立采样后允许以碰撞、可达性和可见性拒绝组合；条件筛选意味着最终分布并非严格统计独立。

每场景两个自由刚体，均带真实碰撞、摩擦、质量和惯量。第二个物体为另一可抓取候选，组合在五种形状/外观变体间变化，并包含第二物体运动。当前不是任意数量密集堆叠场景。

## 无人为观察阶段

settle_steps=0，目标 start_delay_s=0。专家第一步即开始接近，运动驱动按物理子步推进。实际速度受有限加速度约束，从静止连续启动，不设置跳变初速度。同步物理，不包含推理期间不停步的异步仿真。

## 验收

保留原有逐帧摘要、动作对应、独立 segmentation、整段腕部 mask >=32 像素且边距 >=2 像素、真实双侧夹持、辅助全部撤去、持续稳定保持和 >=3.5 cm 运输审计。额外检查错误目标夹持，不能计成功。

动态样本额外要求首次机器人接触前：实际目标相对起点最大位移 >=5 mm、实际峰值速度 >=5 mm/s。该值来自物理真值记录，不是配置标签或抓取后搬运。不会为凑动态阈值添加等待。

启动前检查完整物体外包半径/工作区与初始穿透、沿路径离散全 6D 抓取和接近 IK。该检查不是连续避障规划；实际碰撞、越界、mask 丢失或抓取失败会拒绝样本。侧抓对腕部视野和 Panda 构型的约束更强，不能通过降低 mask 标准凑配额。

## 运行

Python /home/Dts/.conda/envs/Dts/bin/python；仓库 /aidata/Dts/vison-arm。
scripts/collect_spatial_v2.py init --output OUTPUT --quota 3000
scripts/collect_spatial_v2.py run --output OUTPUT --gpus 0 1 2 3 --workers-per-gpu 2
scripts/collect_spatial_v2.py status --output OUTPUT

八个隔离进程，各 2 CPU 线程。仅 GPU 空闲显存 >=8192 MiB 时启动；磁盘保留 200 GiB；STOP 文件停止新任务并排空活动轨迹。campaign.json 固定源文件哈希；修改运行时代码后必须新建输出，不能改写既有计划。每类最多 24,000 个候选，预算耗尽报告缺口，不保证尝试数等于成功数。收集过程不训练模型。

states/、quota-status.json 和 active.json 提供实时进度；successful-trajectories.json 和 training-manifest.json 在调度结束后发布。恢复已有尝试须完整重新审计，不仅信任标志文件。

## 旧数据

outputs/spatial-v2-legacy-300-20261117：每个目标变体 × 背景 × 运动条件选两条，尽量不同初始位置，共 300 条，全部独立重审计。保留原始 split，重新计算训练子集归一化。清洗脚本 scripts/clean_spatial_legacy.py。现有一万余条仍属于旧的固定向下近距离方案，不能描述为新专家轨迹。

## 验证

tests/test_spatial_v2.py 检查独立 RNG、可复现、四类动态覆盖、零等待、多物体配置、完整正交抓取旋转、旧近目标 reset 模式拒绝和向后兼容。实际仿真须独立报告各类/各运动成功数量；不能用单元测试代替物理通过。


## 本次运行与交付入口（2026-11-17）

- 旧数据已完成：outputs/spatial-v2-legacy-300-20261117；300 条全部独立重审计，train/val/test = 233/30/37；归一化只用选中训练样本。
- 最终试采：outputs/spatial-v2-final-qualification-20261117，四类各 30 条成功配额；当前状态以 quota-status.json 为准，不把此前开发试采计入正式配额。
- 正式采集：outputs/spatial-v2-full-20261117，四类各 3,000；只有最终试采完成后自动启动。
- 最终合并：outputs/spatial-v2-dataset-12300-20261117；仅当新数据 12,000 条和旧数据 300 条都齐备时生成 READY.json 与统一训练清单。
- tmux：spatial-v2-collection-20261117。调度入口 scripts/launch_spatial_v2.py，状态 outputs/spatial-v2-launch-status.json；若试采失败、预算不足或资源停止，明确写 halted，不宣称完成。
- 远程运行脚本：outputs/launch-spatial-v2-20261117.sh。正式采集四卡、每卡两个隔离进程，各两个 CPU 线程，不共享模拟器和 EGL 上下文。
- 新版视频：本地转发 http://127.0.0.1:18971/spatial-v2-final/ ，依赖 VS Code SOCKS 通道（本次实际为 33107，重连会改变）；服务只监听远端 localhost。
- 外部 agentview 展示相机已调整为覆盖机械臂和物体，腕部相机位置及学生输入未变。
- 实际抓取倾角通过 HDF5 末端四元数测量：倾斜保留 20–70 度，侧向保留 70–100 度；不能仅凭专家标签通过。
- 测试：175 passed（test_spatial_v2、suspended_collection、suspension、suspended_optimized、data_generation_contract、episode_inspection、grasp_expert、validation_web）。另有 compileall、git diff --check 及未跟踪文件空白检查通过。实际物理试采单独按状态清单报告。
- 工作树原有未提交修改已保留；修改前备份在 development-backups/spatial-v2-*。未安装依赖、未训练模型、未提交、推送或合并。
