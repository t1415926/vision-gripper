# ai-lab 仿真部署（2026-10-29）

本文件描述服务器部署；setup/README.md 中项目内 `.conda/libero-sim` 的路径仅适用于原本地安装。
远程工作目录固定为 `/aidata/Dts/vison-arm`，复用 `/home/Dts/.conda/envs/Dts`，禁止运行 Jetson 专用的 deployment/setup_runtime.sh。

```bash
cd /aidata/Dts/vison-arm
bash scripts/install_sim.sh
./scripts/sim-python scripts/check_sim.py --output outputs/NEW_RUN/libero
./scripts/sim-python scripts/check_sim.py --pro --output outputs/NEW_RUN/pro
./scripts/sim-python scripts/demo_actions.py --output outputs/NEW_RUN/actions-libero
./scripts/sim-python scripts/demo_actions.py --pro --output outputs/NEW_RUN/actions-pro
VISION_RUN_SIM=1 ./scripts/sim-python -m pytest -q -s tests
```

`sim-python` 显式切换到项目根目录，实际执行：
`/home/anaconda3/bin/conda run --no-capture-output -p /home/Dts/.conda/envs/Dts python`。
它隔离 PYTHONPATH 与用户包，设置 MUJOCO_GL=egl、PYOPENGL_PLATFORM=egl。
默认 MUJOCO_EGL_DEVICE_ID=3，可按服务器负载显式覆盖；不会停止或修改其他用户 GPU 任务。
LIBERO 与 PRO 分别使用 `.local/libero`、`.local/liberopro` 配置。

安装器不创建环境，只安装固定源码提交、核心约束和 GPU Torch 2.6.0+cu126（按用户要求便于后续训练）。
上游完整依赖清单 setup/sim-installed.txt 是原本地观测记录（含本地路径），不能直接作为远程 requirements 使用；远程实际版本另存于本次输出目录。
安装与验证分开执行，避免安装重跑覆盖演示结果；check_sim/demo_actions 遇到非空输出目录将拒绝运行。

同步时本地 master 无任何提交，所有项目文件未跟踪；远程原来没有 Git 仓库。因此没有可报告的同步提交 SHA。
使用非破坏性 rsync（无 --delete，带 backup），排除 .git、.conda、.local、third_party、outputs、reports、Python 缓存和私有 token。
同步记录、原始代码快照、文件 SHA-256、本地未提交状态、远程修改 diff、安装日志与验收报告保存在 `outputs/deployment-20261029/`。
原有 `setup/REMOTE_ENVIRONMENT.md` 和 `outputs/setup/` 保留。

此步骤仅验证物理仿真、EGL 双相机渲染、归一化动作接口和 fake-policy HTTP 集成。
零动作、简单平移/夹爪演示、fake-policy 测试均不代表抓取成功、真实模型推理或任务成功率。未实现专家或数据生成模块。
