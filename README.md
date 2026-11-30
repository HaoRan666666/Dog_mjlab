# Dog-mjlab

基于 MJLab 1.4、MuJoCo Warp 和 RSL-RL PPO 的 Unitree Go2 速度跟踪训练项目，支持平地、崎岖地形、楼梯和深度视觉楼梯任务。

## 环境

- Linux、Python 3.11、`uv`
- NVIDIA GPU（CUDA 12.8 驱动）或 CPU 短时验证

```bash
uv sync --locked
./scripts/run_python.sh scripts/list_envs.py
```

在项目根目录安装。启动脚本直接使用 uv 创建的 `.venv/bin/python`，无需激活环境，也不会自动安装或同步依赖。依赖变更后显式运行 `uv sync --locked`。

- `run_train.sh` / `run_play.sh`：分别启动原有训练和播放入口，所有参数原样转发。
- `scripts/run_python.sh`：公共环境启动器，也可运行其他 Python 脚本或 `-m` 模块。
- 可从任意工作目录用脚本路径启动；相对 checkpoint、日志等路径统一以项目根目录解析。
- 缺少 `.venv` 或必要 CUDA 库时给出错误，不会回退到系统 Python。

```bash
./run_train.sh Unitree-Go2-Stairs-Depth --help
./run_play.sh Unitree-Go2-Stairs-Depth --help
```

原有 Python 入口保留，例如在干净环境中仍可运行 `uv run --no-sync python scripts/train.py Unitree-Go2-Flat`；日常使用以下 Shell 启动方式以隔离环境。

沟壑任务的专用脚本按任务存放。Gap Student 的训练、播放和评估入口位于 `scripts/extreme_parkour_gap_student/`，Gap Teacher 的专用评估入口位于 `scripts/extreme_parkour_gap_teacher/`。用法见 [Student 训练与播放](docs/extreme_parkour_gap_student.md) 和 [Teacher 评估](docs/extreme_parkour_deviations.md)。

## 训练

| 任务 | 场景 | 日志目录（位于 `logs/rsl_rl/`） |
| --- | --- | --- |
| `Unitree-Go2-Flat` | 平地 | `go2_flat` |
| `Unitree-Go2-Rough` | 崎岖地形 | `go2_rough` |
| `Unitree-Go2-Stairs` | 楼梯 | `go2_stairs` |
| `Unitree-Go2-Stairs-Depth` | 深度视觉楼梯 | `go2_stairs_depth` |
| `Unitree-Go2-Extreme-Parkour-Gap-Teacher` | Extreme Parkour 六沟 Teacher | `go2_extreme_parkour_gap_teacher` |

```bash
./run_train.sh Unitree-Go2-Flat --agent.run-name flat
./run_train.sh Unitree-Go2-Rough --agent.run-name rough
./run_train.sh Unitree-Go2-Stairs --agent.run-name stairs

# 深度视觉任务
./run_train.sh Unitree-Go2-Stairs-Depth \
  --env.scene.num-envs 16 --agent.run-name stairs_depth

```

Extreme Parkour 单地形复现的训练、评估命令与移植差异见 [Gap Teacher 复现记录](docs/extreme_parkour_deviations.md)。

显存不足时用 `--env.scene.num-envs` 减少并行环境；CPU 验证可加 `--gpu-ids None`，并减少环境数和 `--agent.max-iterations`。

训练日志和 checkpoint 保存在：

```text
logs/rsl_rl/<experiment>/<run>/
├── model_*.pt       # 训练 checkpoint
├── params/         # env.yaml、agent.yaml
└── videos/         # 启用录屏时生成
```

默认每 500 次迭代保存一次，并在训练结束时保存。查看日志：

```bash
./scripts/run_python.sh -m tensorboard.main --logdir logs/rsl_rl
```

续训示例：

```bash
./run_train.sh Unitree-Go2-Rough \
  --agent.resume True \
  --agent.load-run '<run>' \
  --agent.load-checkpoint 'model_500.pt'
```

## 播放模型

任务和配置须与训练时兼容；将 `<run>` 和模型文件名替换为实际值。`--viewer viser` 使用浏览器查看，`--viewer native` 使用桌面窗口。

```bash
./run_play.sh Unitree-Go2-Stairs \
  --checkpoint-file 'logs/rsl_rl/go2_stairs/<run>/model_29999.pt' \
  --num-envs 1 --viewer viser
```

播放默认将策略导出到 checkpoint 所在目录的 `exported/`：

- `policy.pt`：TorchScript
- `policy.onnx`：ONNX

导出文件用于推理，续训使用 `model_*.pt`。重复导出会覆盖同名文件；使用 `--no-export` 可跳过导出。Xbox 手柄连接到运行 Python 的电脑后，可添加 `--gamepad` 控制单环境。

播放已训练的视觉策略并实时查看深度图（替换 `<run>` 和 checkpoint 文件名）：

```bash
./run_play.sh Unitree-Go2-Stairs-Depth \
  --checkpoint-file 'logs/rsl_rl/go2_stairs_depth/<run>/model_29999.pt' \
  --num-envs 1 --viewer viser --no-export --show-depth-images --show-depth-rays
```

实时查看深度图：播放命令添加 `--show-depth-images --viewer viser`，展开 **Depth images** 面板。无视觉 Go2 模型也可附加相机进行观察，图像不会输入原策略；详见 [深度图说明](docs/depth_camera.md#实时深度图)。

键盘控制：添加 `--keyboard`，点击本机弹出的 **Keyboard control** 窗口，按住 `W/S` 前后、`A/D` 横移、`Q/E` 转向；松键归零，空格停止，失焦归零。默认使用任务速度范围的 50%，可用 `--keyboard-speed-scale 1.0` 调整。支持单环境及两种 Viewer，与 `--gamepad` 互斥；需要运行 Python 的电脑有图形桌面和 Tk，浏览器按键不传回服务器。

## GPUFree / 云端部署

需要支持 CUDA 12.8 的 NVIDIA 驱动；不需要启动镜像预装的 Isaac Lab、Isaac Sim 或 ROS2。上传/克隆项目后，在项目根目录首次安装依赖。以下子 Shell 避免继承 Python/动态库配置，并强制 uv 安装到当前项目 `.venv`，退出后不改变原终端环境：

```bash
(
  unset VIRTUAL_ENV PYTHONHOME PYTHONPATH PYTHONUSERBASE
  unset LD_LIBRARY_PATH LD_PRELOAD LD_AUDIT CUDA_HOME CUDA_PATH LIBRARY_PATH
  export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
  uv sync --locked
)

# 最小训练检查；正式训练按需设置环境数和迭代数
./run_train.sh Unitree-Go2-Stairs-Depth \
  --env.scene.num-envs 16 --agent.max-iterations 2 --agent.run-name cloud_smoke
```

启动器清理继承的虚拟环境、Python 和 CUDA 工具链路径，重建 `PATH` 为项目 `.venv/bin` 和标准系统目录；动态发现 Python 的 site-packages，将 `torch/lib`、`nvidia/cuda_nvrtc/lib` 放在 `LD_LIBRARY_PATH` 首位，并包含其余 NVIDIA wheel 库。这同时解决 `libtorch_cuda_linalg.so` 和 `libnvrtc-builtins.so.12.8` 的加载问题，不硬编码 Python/CUDA 版本。仅影响当前启动进程及其子进程，不修改系统或 Isaac Lab 环境。

驱动使用系统动态加载器和存在的 `/usr/local/nvidia/lib{,64}` 容器目录。特殊驱动/NCCL 安装可显式设置 `DOG_MJLAB_EXTRA_LIBRARY_PATH=/your/driver/lib`，追加在项目库之后；不要把 Isaac 的整段库路径传入。`CUDA_VISIBLE_DEVICES`、`NVIDIA_VISIBLE_DEVICES`、NCCL、显示及 MuJoCo 后端设置保留，GPU 选择仍由原 Python 入口处理。

云端播放使用上面的 `--viewer viser` 命令，通过 GPUFree 端口映射访问输出的服务地址，或在本地建立 SSH 隧道：

```bash
ssh -N -L 8080:127.0.0.1:8080 -p <SSH端口> <用户>@<云端主机>
```

浏览器打开 `http://localhost:8080`（以实际服务端口为准）。无桌面服务器不要添加 `--keyboard` 或选择 `--viewer native`；键盘窗口需要服务器本机图形桌面。按 `Ctrl+C` 停止训练或播放。遇到缺库请先按错误提示修复项目依赖，无需修改系统库或 Isaac Lab 安装。

## 保存与分享模型

`logs/` 被 Git 忽略。建议只提交经过评估的模型到 `pretrained/`，同时保留配置并记录训练代码版本：

```bash
mkdir -p pretrained/go2_stairs/my_model
cp 'logs/rsl_rl/go2_stairs/<run>/model_29999.pt' pretrained/go2_stairs/my_model/
cp -r 'logs/rsl_rl/go2_stairs/<run>/params' pretrained/go2_stairs/my_model/

git add pretrained/go2_stairs/my_model/
git commit -m "Add selected Go2 checkpoint"
git push origin HEAD
```

单个文件超过 GitHub 的 100 MiB 限制时，使用 Git LFS 或 GitHub Release。

## 深度视觉架构

`Unitree-Go2-Stairs-Depth` 自动创建 MJLab 射线深度相机。参考 [PROOF](https://syw-robotics.github.io/proof-loco/) 调整图像规格，以下尺寸均为 **H×W**；水平/垂直 FOV 为 **87°/58°**：

```text
27x48 射线深度
  -> 光学 Z、四周各裁 2 像素得到 23x44、RP1 噪声、模糊和 uint8 量化
  -> 7 帧缓存，采样 2 帧 [5,0]，沿用每回合 0/1 步延迟
  -> 共享单帧 CNN，每帧 256 维，由 P-BFM GRU 按旧到新聚合为 256 维
  -> 与 135 维本体观测合并为 391 维，输入 Actor MLP
```

Critic 仍使用原楼梯任务的 777 维观测；训练使用 RSL-RL PPO。GRU 每组深度图从零隐藏状态开始。相机安装、预处理和输入约定见 [深度相机说明](docs/depth_camera.md)，实现位于 `src/perception/` 和 `src/tasks/velocity/rl/depth_encoder.py`。

深度观测为 `uint8 [N,2,23,44]`，导出模型使用归一化的 `float32 [N,2,23,44]`。采样间隔仍为 5 个控制步（100 ms），奖励、地形、噪声、安装随机化和 PPO 配置保持不变。

旧视觉 checkpoint（8 帧或 2 帧直接拼接）与 GRU Actor 不兼容，需重新训练；已有无视觉 checkpoint 仍可用原任务播放并旁路查看相机。相机规格的历史验证见 [相机规格冒烟报告](docs/reports/PROOF_CAMERA_SMOKE_REPORT.md)。

深度任务播放时，使用对应任务名与 checkpoint；检查相机视野无需模型：

```bash
./run_play.sh Unitree-Go2-Stairs-Depth \
  --agent zero --num-envs 1 --viewer viser --show-depth-rays
```

## 配置与文档

- 任务配置：`src/tasks/velocity/config/go2/`
- 公共奖励和环境：`src/tasks/velocity/`
- 地形：`src/terrains/`
- 深度相机：`src/perception/`
- 任务地形预览：`./scripts/run_python.sh scripts/visualize_terrain.py Unitree-Go2-Stairs`；加 `--play` 查看播放地形，加 `--seed 42` 指定随机种子。省略任务名浏览通用地形预设；预览使用当前代码配置，不读取历史训练日志。
- [MJLab 迁移记录](docs/reports/MJLAB_1_4_MIGRATION_REPORT.md)

参考 [Unitree RL MJLab](https://github.com/unitreerobotics/unitree_rl_mjlab)。深度模块来自 [RoboParty/P-BFM](https://github.com/Roboparty/P-BFM)，适用 [CC BY-NC 4.0](docs/third_party/P-BFM-LICENSE.txt)。更多命令参数使用 `--help` 查看。
