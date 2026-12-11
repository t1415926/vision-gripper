> ai-lab 服务器请先阅读 [AI_LAB_DEPLOYMENT.md](AI_LAB_DEPLOYMENT.md)。本部署的脚本固定复用 `/home/Dts/.conda/envs/Dts`；下文项目内环境路径为原本地记录。

# 本地 LIBERO / LIBERO-PRO 仿真环境

本项目采用 RPent 配套的 RLinf `rpent` 分支，并非上游原始 LIBERO 的旧版依赖组合。
模型推理计划放在远程服务器；本地环境只负责物理仿真、渲染与观测/动作接口。

## 启动

在项目根目录执行（包装脚本会使用项目内 Python 环境，不需要修改系统 Python）：

```bash
./scripts/sim-python scripts/check_sim.py
./scripts/sim-python scripts/check_sim.py --pro
```

运行结果保存在 `outputs/libero/` 和 `outputs/pro/`，各含双相机预览图、MP4 和 JSON 报告。
此检查只执行零动作，验证资产、初始状态、步进与渲染，不代表机器人已学会完成任务。
默认 EGL 离屏渲染，可以直接查看输出文件，无需创建桌面窗口。

需要交互使用 Python 时：

```bash
conda activate "$PWD/.conda/libero-sim"
export LIBERO_CONFIG_PATH="$PWD/.local/libero"
export HF_HOME="$PWD/.local/huggingface"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

## 版本与目录

- Python 3.11；核心依赖约束见 `sim-constraints.txt`。
- `.conda/libero-sim`：独立运行环境。
- `third_party/LIBERO`、`third_party/LIBERO-PRO`：可编辑源码安装与场景资产。
- `.local`：项目专用配置、下载缓存。
- 不安装 VLA 权重或训练数据；CPU PyTorch 仅用于加载初始状态等仿真侧操作。

两端连接时还需单独实现或接入远程推理客户端，校对图像方向、动作归一化和控制时域。

## 资产来源

LIBERO-PRO 的 `rpent` 源码包含完整 PRO 资产。标准 LIBERO 资产复用其中与上游逐文件 Git blob SHA-1 相符的 585 个文件；清单见 `libero-assets-manifest.json`。准备命令：

```bash
./scripts/sim-python scripts/prepare_libero_assets.py
```

检查脚本为 LIBERO 与 PRO 分别设置 `.local/libero`、`.local/liberopro`，因为两个包使用同名 `LIBERO_CONFIG_PATH` 环境变量。自定义程序也应在导入前选择正确目录，并将两种环境放在独立进程中。

## 复现安装

源码提交固定在 `sources.json`，核心版本约束在 `sim-constraints.txt`，本机已解析依赖清单在 `sim-installed.txt`。在具有 Conda、Git/curl 的 Linux 环境中执行：

```bash
bash scripts/install_sim.sh
```

该脚本下载固定提交的源码及资产，安装 CPU PyTorch，依次验证标准 LIBERO 和 PRO。所有下载仅涉及公开代码和仿真资产。启动脚本清除继承的 `PYTHONPATH`，避免系统 ROS 包进入隔离环境。

## 本机验证结果（2026-10-26）

- Python 3.11.17、MuJoCo 3.3.0、robosuite 1.5.2、NumPy 1.26.4、PyTorch 2.6.0+cpu。
- `pip check` 通过；EGL 实际渲染通过。
- 标准 LIBERO 585 个资产、PRO 864 个资产逐文件哈希核验通过。
- `libero_object` 与 `libero_object_swap` 各完成任务 0 的固定初态加载和 40 步零动作验证，全局/手腕相机均正常。
- 输出：`outputs/libero/preview.mp4`、`outputs/pro/preview.mp4`，以及同目录 PNG/JSON。
- 未接入远程推理，不代表策略任务成功率。

## 简单动作接入

```bash
./scripts/sim-python scripts/demo_actions.py --pro
# 标准 LIBERO
./scripts/sim-python scripts/demo_actions.py
```

演示共 155 步（20 Hz，7.75 秒仿真时间）：张开夹爪、抬升、X/Y 正反向小幅移动、闭合和重新张开。输出在 `outputs/actions-pro/` 或 `outputs/actions-libero/`：`demo.mp4`、分阶段截图、逐步 `actions.jsonl`、实测 `report.json`。脚本自动检查位移方向、状态有限性和夹爪开合变化。

当前 Panda/OSC_POSE 接口为 7 维 `[dx, dy, dz, drot_x, drot_y, drot_z, gripper]`，输入范围为 [-1, 1]。这是归一化控制输入，不是直接的米/弧度位姿。默认控制器参考系是机器人基座，平移缩放范围 ±0.05 m、旋转缩放范围 ±0.5 rad；实际运动由控制器和物理动态决定，不能用输入直接当实测位移。当前夹爪 -1 张开、+1 闭合，已实际验证。旋转分量在此演示中保持为零，尚未验证旋转轴。

2026-10-26：标准版与 PRO 均通过此动作检查。PRO 抬升约 3.66 cm，X/Y 测试各移动约 2–3 cm。此演示不执行抓取，不依赖物体真值来宣称任务成功，也未接入远程模型。

## 开发接口

可复用接口位于 `vision_arm/sim.py`，调用说明见 `docs/action-api.md`。最小示例：

```bash
./scripts/sim-python scripts/example_actions.py
```

原有动作演示已改用此接口；基础用法为 `LiberoSim` 上下文、`Action.delta/open_gripper/close_gripper`、`step/repeat/execute`。
