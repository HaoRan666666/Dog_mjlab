# Dog-mjlab · 训练框架

使用 MJLab + MuJoCo Warp + RSL-RL PPO，支持 Unitree Go2 在平地、崎岖地形和楼梯上的速度跟踪训练。


## 1. 安装环境

- 依赖现已锁定到 MJLab 1.4.0。迁移细节、验证记录和回退步骤见
  [迁移报告](docs/reports/MJLAB_1_4_MIGRATION_REPORT.md)。
- 默认 `.venv` 已同步到 MJLab 1.4.0，直接使用 `uv run` 即可。
  若当前终端曾设置 `UV_PROJECT_ENVIRONMENT`，可执行 `unset UV_PROJECT_ENVIRONMENT` 恢复使用默认环境。

- 环境要求：Linux、Python 3.11、uv，以及支持 CUDA 12.8 的 NVIDIA GPU 驱动。
- 以下命令在项目根目录执行；`uv run` 自动使用 `.venv`，无需手动激活。

```bash
uv sync
uv run python scripts/list_envs.py
```

## 2. 训练与日志

- `Unitree-Go2-Flat`：平地速度跟踪。
- `Unitree-Go2-Rough`：崎岖地形速度跟踪。
- `Unitree-Go2-Stairs`：正金字塔楼梯 15%、倒金字塔楼梯 65%、平地 20%；台阶高度 0.01～0.2 m，平台宽度 1.5 m，训练共 20 个等级（0～19）并从 0 级开始。Actor 不接收高度扫描，Critic 保留高度扫描，双方均使用 3 帧历史观测；除超时外只有 `base_link` 接触地形才终止回合，默认使用 1024 个训练环境。训练 episode 为 8 秒，指令重采样间隔为 8 秒；航向控制仍可能逐步更新目标角速度。
- 默认使用 TensorBoard，可加 `--agent.logger wandb` 切换日志后端。

```bash
# 平地 / 崎岖地形 / 楼梯
uv run python scripts/train.py Unitree-Go2-Flat --agent.run-name flat
uv run python scripts/train.py Unitree-Go2-Rough --agent.run-name rough
uv run python scripts/train.py Unitree-Go2-Stairs --agent.run-name stairs

# 查看训练日志
uv run tensorboard --logdir logs/rsl_rl
```

显存不足时，可在训练命令后添加 `--env.scene.num-envs 256`，再按显存情况调整。楼梯任务使用自动接触缓冲容量（`nconmax=None`），地形规模、并行环境数和视频渲染都会影响显存占用。

Go2 三个任务的训练和播放均启用关节位置指令延迟：在 `0、1、2` 个物理步中均匀随机采样，
当前物理步长 `5 ms`，对应 `0、5、10 ms`。采用 MJLab 1.4 原生内置执行器融合机制，
每个环境的髋、大腿、小腿共12个关节共享一个延迟值，各环境分别采样；每个控制步重新采样一次，并在该控制步的4个物理子步内保持。
reset 时仅清空对应环境的历史，首次指令填充历史，避免读到上一回合的目标。
配置位于 `src/tasks/velocity/config/go2/common.py`，通过 `dataclasses.replace` 给机器人原生 `BuiltinPositionActuatorCfg` 设置延迟参数；旧的独立分组适配文件已移除。
将 `delay_min_lag` 和 `delay_max_lag` 都设为 `0` 可关闭延迟。
本项模拟目标指令传输延迟，观测和 PD 增益保持原配置。正在运行的进程需重新启动才会生效。

### 训练录屏与状态查看

```bash
uv run python scripts/train.py Unitree-Go2-Stairs \
  --agent.run-name stairs --video True \
  --video-length 200 --video-interval 2000
```

- 训练视频保存至 `<run>/videos/train/`。长度和间隔以环境控制步计；当前 Go2 控制周期为 0.02 秒，200 步约为 4 秒。
- 默认录制环境 0，并绘制最多 2 个邻近环境作为背景，不是全部训练环境的全景。
- TensorBoard 显示聚合训练指标；`play.py` 运行 checkpoint 对应的独立评估环境。
- 当前 `train.py` 尚未接入实时 Viewer，不能通过 `--viewer viser` 查看正在训练的全部环境。

Go2 默认相机跟踪 `base_link`，距离 1.5 m、俯仰角 -10°、方位角 90°。楼梯遮挡视线时，可在训练命令后添加以下参数尝试更高的俯视视角；它们不会修改已有视频：

```bash
--env.viewer.distance 3.0 --env.viewer.elevation -45.0 --env.viewer.max-extra-envs 0
```

具体运行使用的相机参数以 `<run>/params/env.yaml` 为准。视频中看不到机器人时，还需检查实际跟踪位置和渲染状态，不能仅凭画面认定机器人未生成。

## 3. 模型保存与续训

- 平地保存目录：`logs/rsl_rl/go2_flat/<run>/`。
- 崎岖地形保存目录：`logs/rsl_rl/go2_rough/<run>/`。
- 台阶地形保存目录：`logs/rsl_rl/go2_stairs/<run>/`。
- 保存时机：默认每 500 次迭代及训练结束时保存 checkpoint。
- 配置快照：运行目录下的 `params/`。

TensorBoard 的 `--logdir logs/rsl_rl` 可同时查看所有任务；仅查看 Rough 时使用 `--logdir logs/rsl_rl/go2_rough`。已有日志保持原位置，正在运行的训练仍写入启动时的目录。

Stairs 使用上游正金字塔台阶、倒金字塔台阶和平地。机器人从地形中心向外运动时，正金字塔对应下台阶，倒金字塔对应上台阶；实际运动方向仍由速度指令和机器人朝向决定。采用 MJLab 1.4 默认地形机制：训练时每种地形一列，形成 20 行 × 3 列，按 15%/65%/20% 分配机器人（整数分配存在取整）。1024 环境初始分配为 154/665/205。`curriculum=True` 时生成器忽略 `num_cols`，仍保留原台阶高度范围和课程升降级规则；Play 使用随机生成的 5×5 地形。

断点续训示例（替换运行目录和 checkpoint 文件名）：

```bash
uv run python scripts/train.py Unitree-Go2-Rough \
  --agent.resume True --agent.load-run '<run>' --agent.load-checkpoint 'model_500.pt'
```

续训默认从对应任务目录查找；若要从旧 `go2_velocity` 目录续训，添加 `--agent.experiment-name go2_velocity`（新日志也会写入该目录）。旧 checkpoint 仍可通过完整路径播放。

## 4. 策略播放

- 将运行目录和模型文件名替换为实际值，任务须与训练时一致。
- 浏览器查看：使用 `--viewer viser`，打开终端输出的地址。
- 桌面窗口：使用 `--viewer native`。

```bash
uv run python scripts/play.py Unitree-Go2-Flat \
  --checkpoint-file 'logs/rsl_rl/go2_flat/<flat_run>/model_4999.pt' \
  --num-envs 1 --viewer viser

uv run python scripts/play.py Unitree-Go2-Rough \
  --checkpoint-file 'logs/rsl_rl/go2_rough/<rough_run>/model_4999.pt' \
  --num-envs 1 --viewer viser

uv run python scripts/play.py Unitree-Go2-Stairs \
  --checkpoint-file 'logs/rsl_rl/go2_stairs/<stairs_run>/model_500.pt' \
  --num-envs 16 --viewer viser --no-export
```

Viser 可显示多个评估环境，并选择单个环境查看；这些环境与训练进程中的环境相互独立。播放录屏可添加 `--video --video-length 200`，输出至 `<run>/videos/play/`。`--no-terminations` 可禁用评估时的回合终止条件。

### Xbox 蓝牙手柄

播放专用代码集中在 `src/playback/`：`gamepad.py` 读取设备输入，
`gamepad_command.py` 将输入转换为环境速度指令；`scripts/play.py` 负责命令行入口和接入。

在运行 `play.py` 的 Linux 电脑上，通过系统蓝牙设置配对 Xbox 手柄，然后确认设备存在：

```bash
ls /dev/input/js*
uv run python scripts/play.py Unitree-Go2-Stairs \
  --checkpoint-file 'logs/rsl_rl/go2_stairs/2026-11-04_01-22-03_stairs/model_14999.pt' \
  --num-envs 1 --viewer native --no-export --gamepad
```

左摇杆上下控制前后、左右控制横移；右摇杆左右控制转向。摇杆回中时速度指令归零，
默认使用任务自身的训练速度范围；可用 `--gamepad-speed-scale 1.5` 额外调整倍率。
默认死区为 `0.12`，可用 `--gamepad-deadzone 0.2` 调整。
手柄断开并被系统检测到后，速度指令保持零；重新连接后需重启播放。

默认读取 `/dev/input/js0`，其他设备可用 `--gamepad-device /dev/input/js1` 指定。
程序自动识别 Xbox 的 `RX/RY` 和蓝牙 HID 的 `Z/RZ` 右摇杆映射，并打印设备轴代码和所选编号。
特殊驱动可通过 `--gamepad-axes 1 0 3` 指定前后、横移、转向轴编号，
通过 `--gamepad-signs -1 -1 -1` 指定三个轴的方向（各项只能为 `-1` 或 `1`）。
此功能只支持单环境，也支持 `--viewer viser`，启用后替代网页速度滑块。
手柄必须连接到运行 Python 的电脑，连接在远程浏览器所在电脑上不会传输输入。
若没有 `js*` 设备，请检查配对状态及系统的 `joydev` 驱动；若提示权限不足，请检查设备读取权限。
旧 checkpoint 仍需匹配训练时的观测配置，手柄功能不会自动修复观测维度差异。

## 5. 模型导出

播放默认在打开 Viewer 前导出以下文件，均包含策略的观测归一化：

- `<run>/exported/policy.onnx`：ONNX 推理模型，附带环境元数据。
- `<run>/exported/policy.pt`：TorchScript 推理模型，不是训练 checkpoint。

- 添加 `--no-export` 可跳过导出。
- 同一运行目录再次导出会覆盖这两个文件。
- 训练期间不导出，历史目录根部的旧 `policy.onnx` 不会更新。

## 6. 地形预览

地形预览无需 checkpoint，可在浏览器中调整地形参数、难度并选择 `Unitree Go2` 静态模型：

```bash
uv run python scripts/visualize_terrain.py
```

## 7. 配置位置

```text
src/tasks/velocity/config/go2/
├── __init__.py   # 任务注册
├── common.py     # Go2 公共配置和播放设置
├── flat.py       # 平地任务
├── rough.py      # 崎岖地形任务
├── stairs.py     # 楼梯任务
└── rl_cfg.py     # 共用 PPO 配置

src/terrains/
├── __init__.py
├── stairs.py     # 楼梯地形预设
└── platform.py   # 双层平台几何与预设
```

- 任务配置：`src/tasks/velocity/config/go2/flat.py`、`rough.py`、`stairs.py`；分别维护各任务的观测、奖励权重、终止条件及训练/播放设置。
- Go2 公共配置：`src/tasks/velocity/config/go2/common.py`，绑定机器人、传感器和默认奖励参数；三个任务独立创建配置，不互相继承。
- 通用速度任务默认配置：`src/tasks/velocity/velocity_env_cfg.py`；奖励计算函数：`src/tasks/velocity/mdp/rewards.py`。共用 PPO 参数位于 `config/go2/rl_cfg.py`。
- 机器人模型：`src/assets/robots/unitree_go2/`。
- 通用地形：`src/terrains/stairs.py`、`platform.py`，每种地形一个文件；机器人环境配置负责选择地形及设置训练/播放参数。
- 无视觉任务使用原生 `ManagerBasedRlEnv` 和 MJLab 1.4 地形机制；视觉任务通过少量环境连接代码接入 P-BFM 深度模块，详见[深度相机使用说明](docs/depth_camera.md)。Rough 训练为 10×7，Stairs 为 20×3；两者 Play 均为随机 5×5，Flat 使用平面。旧版地形列展开和初始分配适配已移除。
- 调整单个任务的奖励时，在对应任务文件内修改 `cfg.rewards`；公共默认奖励的修改会影响所有未覆盖该项的任务。当前三个 Go2 任务沿用同一套默认奖励。
- `platform.py` 提供可复用地形，目前没有注册独立的 Go2 平台训练任务。
- 更多命令参数：使用 `--help` 查看。

## 8. 深度视觉台阶任务

`Unitree-Go2-Stairs-Depth` 在原楼梯任务上给Actor增加深度输入，配置位于 `src/tasks/velocity/config/go2/stairs_depth.py`。保留P-BFM逐帧共享CNN：8帧各输出256维特征，按旧到新拼接2048维，与原135维本体观测一同进入MLP。**不使用GRU**，Actor隐藏层仍512/256/128，Critic、PPO、Runner沿用原实现，无速度估计器或辅助loss。

```bash
uv run python scripts/train.py Unitree-Go2-Stairs-Depth \
  --env.scene.num-envs 16 --agent.max-iterations 2 --agent.run-name stairs_depth

uv run python scripts/play.py Unitree-Go2-Stairs-Depth \
  --checkpoint-file 'logs/rsl_rl/go2_stairs_depth/<run>/model_1.pt' \
  --num-envs 1 --viewer viser --no-export
```

第三视角检查扫描范围可运行 `uv run python scripts/play.py Unitree-Go2-Stairs-Depth --agent zero --num-envs 1 --viewer viser --show-depth-rays`；颜色和操作见[扫描范围说明](docs/depth_camera.md#第三视角检查扫描范围)。

任务自动创建相机；旧独立相机开关已移除。默认16训练环境，CPU训练可加`--gpu-ids None`。原无视觉任务仍可用；此前`go2_stairs_pbfm_depth`的旧模型和原无视觉模型都不能直接加载到新深度任务，需要重新训练。

导出使用原生CNNModel的两个输入：135维本体观测和float32 `[1,8,18,32]` 深度（外部uint8/255）；TorchScript调用`policy(obs, [depth])`，ONNX输入名为`obs`、`depth_image`。

已通过CPU/GPU短时PPO更新、CNN梯度、保存加载、导出、实际Train/Play入口及Viser服务端验证；未完成长期爬阶训练或证明视觉收益。详见[方案](docs/reports/PBFM_DEPTH_REPRODUCTION_PLAN.md)和[差异、测试结果与命令](docs/reports/PBFM_DEPTH_REPRODUCTION_REPORT.md)。

## 参考

- [Unitree RL MJLab](https://github.com/unitreerobotics/unitree_rl_mjlab)
- 深度感知与视觉策略参考 [RoboParty/P-BFM](https://github.com/Roboparty/P-BFM)，派生模块适用 CC BY-NC 4.0；[深度模块来源说明](docs/depth_camera.md#来源与许可)与[视觉移植许可说明](docs/reports/PBFM_DEPTH_REPRODUCTION_REPORT.md)。
