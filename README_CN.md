<h1 align="center">Dog-mjlab</h1>

<p align="center"><strong>Vision-Based Quadrupedal Locomotion and Parkour</strong></p>

<p align="center">
  <a href="https://github.com/mujocolab/mjlab"><img alt="MJLab 1.4" src="https://img.shields.io/badge/MJLab-1.4-365f87"></a>
  <a href="https://github.com/google-deepmind/mujoco_warp"><img alt="MuJoCo Warp" src="https://img.shields.io/badge/Physics-MuJoCo%20Warp-365f87"></a>
  <a href="https://github.com/leggedrobotics/rsl_rl"><img alt="RSL-RL" src="https://img.shields.io/badge/RL-RSL--RL-365f87"></a>
</p>

<p align="center"><a href="README.md">English</a> · <strong>中文</strong></p>

Dog-mjlab 是面向 **Unitree Go2** 四足机器人的强化学习运动控制研究项目。项目在仿真中研究深度视觉引导的台阶攀爬与沟壑跨越，并提供基于 PPO 的无相机基线。视觉楼梯采用 PPO 训练 CNN–GRU Actor，视觉沟壑采用独立的循环深度策略，从可读取仿真特权信息的 Parkour Teacher 蒸馏得到。

## 演示

<table>
  <tr>
    <th width="50%">视觉台阶攀爬</th>
    <th width="50%">盲走台阶攀爬</th>
  </tr>
  <tr>
    <td align="center"><img src="assets/demos/gif/visual_stairs_20cm.gif" alt="Go2 攀爬 20 cm 台阶，左上角显示策略深度图" width="420"><br>台阶高 20 cm · 前进指令 1.2 m/s · <a href="assets/demos/mp4/go2_depth_stairs_20cm.mp4">完整 MP4</a></td>
    <td align="center"><img src="assets/demos/gif/blind_stairs_15cm.gif" alt="Go2 使用本体观测攀爬 15 cm 台阶" width="420"><br>台阶高 15 cm · 前进指令 1.2 m/s · <a href="assets/demos/mp4/go2_blind_stairs_15cm.mp4">完整 MP4</a></td>
  </tr>
  <tr>
    <th>视觉沟壑 Student</th>
    <th>梅花桩</th>
  </tr>
  <tr>
    <td align="center"><img src="assets/demos/gif/gap_student_l9_80cm.gif" alt="视觉 Gap Student 跨过六道 80 cm 宽的沟，右上角显示灰度策略深度图" width="420"><br>L9 · 沟宽 80 cm · 前进指令 0.8 m/s<br>通过 6/6 道沟 · 14.74 秒 · <a href="assets/demos/mp4/gap_student_l9_80cm.mp4">完整 MP4</a></td>
    <td align="center"><img src="assets/demos/gif/stones_student_l4_20cm.gif" alt="视觉 Stones Student 踩过全部 10 根梅花桩，右上角显示灰度深度输入" width="420"><br>L4 · 桩面边长 20 cm · 前进指令 0.5 m/s<br>踩到 10/10 根桩 · 6.84 秒 · <a href="assets/demos/mp4/stones_student_l4_20cm.mp4">完整 MP4</a></td>
  </tr>
</table>

## 技术亮点

- **深度视觉感知。** 射线距离转为光轴深度，经裁剪后送入各任务专用的 CNN–GRU。视觉楼梯模拟图像噪声、相机安装扰动和观测延迟。Gap Student 使用固定的相机帧延迟。
- **从特权策略蒸馏视觉策略。** 参考 Extreme Parkour，Teacher 对 Student 自己跑出的轨迹逐步标注动作。仿真中的真实航点方向用于监督视觉 yaw 预测。
- **地形课程与任务奖励。** 崎岖地形和楼梯依据指令行进距离与回合结果调整难度。Gap PPO 跟踪航点方向与速度，同时惩罚机身碰撞和足端踩边。Gap 地形课程基于行进距离。

## 架构

### 视觉楼梯 Actor

![视觉楼梯 Actor、双帧 CNN–GRU、本体观测、关节动作和独立的 PPO Critic](assets/figures/visual-stairs-actor-zh.svg)

楼梯相机将 **27 × 48** 射线深度图裁为 **23 × 44**（高 × 宽），加入模拟图像噪声，经模糊处理后量化为 uint8。50 Hz 控制循环逐步写入七帧缓存，读取帧龄为 `[5, 0]` 的两帧，叠加每回合随机取零或一个控制步的延迟。共享 CNN 将每帧编码为 256 维。GRU 对每对图像从零状态开始，输出 256 维视觉特征。Actor 将其与 135 维本体观测拼接为 391 维，输出 12 维关节位置动作。PPO Critic 单独读取 777 维观测。 [相机与导出说明](docs/depth_camera.md) · [编码器实现](src/tasks/velocity/rl/depth_encoder.py)

### 沟壑 Teacher–Student 训练

![沟壑任务从奖励驱动的 PPO 到 Student 驱动轨迹的在线蒸馏](assets/figures/gap-teacher-student-zh.svg)

第一阶段使用 PPO 和仿真特权信息训练 Gap Teacher。第二阶段冻结 Teacher，并用其权重初始化 Student 控制网络。蒸馏时，Teacher 读取真实航点 yaw、132 个地形高度采样点（scandots）、仿真真值机身速度和本体历史，为 Student 到达的状态标注动作。Student 用 32 维视觉地形特征替代编码后的 scandots。其独立的 CNN–GRU 以 10 Hz 接收一张延迟一帧的 **58 × 87** 浮点深度图，循环状态跨视觉更新保留，并在环境重置时清零。视觉网络还预测当前和下一航点的相对 yaw。

Student 在每个控制步计算动作 L2 损失，在每次视觉更新时计算 yaw L2 损失。训练时，当前航点的带符号 yaw 误差小于 0.6 rad 时，Actor 使用断开梯度的视觉预测，否则使用仿真真值。播放时使用视觉 yaw，机身速度默认仍取仿真真值。 [Teacher 复现说明](docs/extreme_parkour_deviations.md) · [Student 训练与评估](docs/extreme_parkour_gap_student.md)

## 支持任务

| 任务 | 入口 | Actor 感知与训练方式 |
| --- | --- | --- |
| 平地 | `Unitree-Go2-Flat` | 基于本体观测的 PPO 速度跟踪 |
| 崎岖地形 | `Unitree-Go2-Rough` | 本体观测和地形高度扫描，使用 PPO |
| 盲走楼梯 | `Unitree-Go2-Stairs` | 基于本体观测的 PPO 速度跟踪 |
| 视觉楼梯 | `Unitree-Go2-Stairs-Depth` | 本体观测和深度 CNN–GRU，使用 PPO |
| 沟壑 Teacher | `Unitree-Go2-Extreme-Parkour-Gap-Teacher` | 特权观测和 scandots，使用 PPO |
| 沟壑 Student | `scripts/extreme_parkour_gap_student/train.py` · `scripts/extreme_parkour_gap_student/play.py` | 深度 CNN–GRU 和在线 Teacher–Student 蒸馏 |
| 梅花桩 Teacher | `Unitree-Go2-Extreme-Parkour-Stones-Teacher` | 特权观测和 scandots，使用 PPO |
| 梅花桩 Student | `scripts/train_extreme_parkour_stones_student.py` · `scripts/play_extreme_parkour_stones_student.py` | 深度 CNN–GRU 和在线 Teacher–Student 蒸馏 |

已注册任务使用通用训练和播放入口。视觉沟壑 Student 使用专用的训练、播放和评估脚本。梅花桩 Teacher 和 Student 均位于 `feat/extreme-parkour-stones-teacher` 分支，评估脚本统计每桩踩踏率和赛道通关率。 [速度任务注册](src/tasks/velocity/config/go2/__init__.py) · [Gap Teacher 注册](src/tasks/extreme_parkour/__init__.py)

## 实验结果

| 场景 | 仿真结果 |
| --- | --- |
| 视觉台阶攀爬 | 最大台阶高度 **25 cm** |
| 视觉沟壑跨越 | 最大沟宽 **80 cm** |
| 视觉梅花桩 | **6.84 秒**踩到 **10/10 根桩** |

表中的障碍尺寸来自作者报告的仿真示例。仓库提供固定等级沟壑评估脚本和冒烟测试记录，这些示例的完整成功率基准及实机验证尚无记录。沟壑评估统计六沟通关率、连续跨沟数量和航点完成率。Student 评估还统计落地稳定性。 [楼梯地形预设](src/terrains/stairs.py) · [沟壑几何与指标](docs/extreme_parkour_deviations.md) · [Student 评估协议](docs/extreme_parkour_gap_student.md#六沟壑评估)

## 预训练模型

| 策略 | 模型类型 | 版本 | 下载 |
| --- | --- | --- | --- |
| 盲走楼梯 PPO | Checkpoint、TorchScript、ONNX | `v1.0.0` | [Checkpoint](https://github.com/HaoRan666666/Dog_mjlab/releases/download/models-stairs-v1.0.0/stairs-v1.0.0-checkpoint.pt) · [TorchScript](https://github.com/HaoRan666666/Dog_mjlab/releases/download/models-stairs-v1.0.0/stairs-v1.0.0-torchscript.pt) · [ONNX](https://github.com/HaoRan666666/Dog_mjlab/releases/download/models-stairs-v1.0.0/stairs-v1.0.0-onnx.onnx) |
| 视觉楼梯 PPO | Checkpoint | `v1.0.0` | [Checkpoint](https://github.com/HaoRan666666/Dog_mjlab/releases/download/models-stairs-depth-v1.0.0/stairs-depth-v1.0.0-checkpoint.pt) |
| 沟壑 Teacher PPO | Checkpoint、TorchScript、ONNX | `v1.0.0` | [Checkpoint](https://github.com/HaoRan666666/Dog_mjlab/releases/download/models-gap-teacher-v1.0.0/gap-teacher-v1.0.0-checkpoint.pt) · [TorchScript](https://github.com/HaoRan666666/Dog_mjlab/releases/download/models-gap-teacher-v1.0.0/gap-teacher-v1.0.0-torchscript.pt) · [ONNX](https://github.com/HaoRan666666/Dog_mjlab/releases/download/models-gap-teacher-v1.0.0/gap-teacher-v1.0.0-onnx.onnx) |
| 视觉沟壑 Student | Checkpoint | `v1.0.0` | [Checkpoint](https://github.com/HaoRan666666/Dog_mjlab/releases/download/models-gap-student-v1.0.0/gap-student-v1.0.0-checkpoint.pt) |

首批归档仍随 Git 提供，后续权重通过 Release 单独下载。参见 [模型索引与维护指南](pretrained/README.md) 和 [GitHub Releases](https://github.com/HaoRan666666/Dog_mjlab/releases)。

Stepping Stones Teacher 使用独立开发分支。 [下载 v1.0.0 checkpoint](https://github.com/HaoRan666666/Dog_mjlab/releases/download/models-stones-teacher-v1.0.0/stones-teacher-v1.0.0-checkpoint.pt)

```bash
python scripts/download_models.py --list
python scripts/download_models.py --all
```

在仓库根目录播放归档 checkpoint。

```bash
./run_play.sh Unitree-Go2-Stairs \
  --checkpoint-file pretrained/go2_stairs/2026-11-18_model_29999/model_29999.pt \
  --num-envs 1 --viewer viser --no-export

./run_play.sh Unitree-Go2-Stairs-Depth \
  --checkpoint-file pretrained/go2_stairs_depth/2026-11-21_model_28000/model_28000.pt \
  --num-envs 1 --viewer viser --no-export --show-depth-images

./run_play.sh Unitree-Go2-Extreme-Parkour-Gap-Teacher \
  --checkpoint-file pretrained/go2_extreme_parkour_gap_teacher/2026-11-23_model_15000/model_15000.pt \
  --viewer viser --terrain-level 9 --no-export

./scripts/run_python.sh scripts/extreme_parkour_gap_student/play.py \
  --checkpoint-file pretrained/go2_extreme_parkour_gap_student/2026-12-01_model_15000/model_15000.pt \
  --viewer viser --terrain-level 9 --show-depth-images
```

## 快速开始

使用 Linux、Python 3.11 和 `uv`。GPU 训练需要兼容锁定版 CUDA 12.8 PyTorch wheel 的 NVIDIA 驱动。CPU 可用于短时检查。

```bash
git clone https://github.com/HaoRan666666/Dog_mjlab.git
cd Dog_mjlab
uv sync --locked
./scripts/run_python.sh scripts/list_envs.py
```

启动脚本使用仓库的 `.venv`。

## 训练与播放

### 训练

```bash
./run_train.sh Unitree-Go2-Stairs-Depth \
  --env.scene.num-envs 16 --agent.run-name stairs_depth

./run_train.sh Unitree-Go2-Extreme-Parkour-Gap-Teacher \
  --env.scene.num-envs 128 --env.sim.nconmax 48 --agent.run-name gap_teacher

# 蒸馏前下载固定版本的 Teacher
python scripts/download_models.py --model gap-teacher --version v1.0.0

./scripts/run_python.sh scripts/extreme_parkour_gap_student/train.py \
  --teacher-checkpoint pretrained/go2_extreme_parkour_gap_teacher/2026-11-23_model_15000/model_15000.pt \
  --num-envs 128 --nconmax 48
```

速度跟踪基线可用 `./run_train.sh <task-id>` 启动。上述并行环境数可按需调整，训练结果写入 `logs/rsl_rl/`。 [地形课程](docs/terrain_curriculum.md) · [Student 续训与指标](docs/extreme_parkour_gap_student.md)

### 播放与监控

将 `STAIRS_DEPTH_CKPT` 设为自行训练得到的视觉楼梯 checkpoint。

```bash
./run_play.sh Unitree-Go2-Stairs-Depth \
  --checkpoint-file "$STAIRS_DEPTH_CKPT" --num-envs 1 --viewer viser \
  --no-export --show-depth-images --show-depth-rays

./scripts/run_python.sh -m tensorboard.main --logdir logs/rsl_rl
```

浏览器打开 Viser 输出的地址，默认通常为 `http://localhost:8080`。通用播放入口在省略 `--no-export` 时导出已训练策略。Gap Student 使用专用 Viewer 入口和 checkpoint 加载器。PPO 训练记录到 TensorBoard，Student 蒸馏记录到 `metrics.jsonl`。 [深度可视化与导出](docs/depth_camera.md)

## 仓库结构

```text
Dog_mjlab/
├── assets/                        # 首页架构图与演示素材
│   ├── demos/
│   └── figures/
├── docs/                          # 技术说明和第三方许可
├── pretrained/                    # 模型索引、训练归档资料与本地下载
├── scripts/                       # 通用入口和任务专用脚本
│   ├── extreme_parkour_gap_student/
│   └── extreme_parkour_gap_teacher/
├── src/
│   ├── assets/                    # Go2 机器人模型与网格
│   ├── parkour_student/           # 视觉策略、环境和蒸馏
│   ├── perception/                # 射线深度感知与预处理
│   ├── playback/                  # 可视化与手动控制
│   ├── tasks/
│   │   ├── extreme_parkour/        # Gap Teacher 环境与 PPO
│   │   └── velocity/              # Go2 速度任务与视觉楼梯 Actor
│   └── terrains/                  # 地形生成器
├── tests/                         # Gap Teacher 与 Student 回归测试
├── run_train.sh
└── run_play.sh
```

## 致谢

- Go2 任务源自 [Unitree RL MJLab](https://github.com/unitreerobotics/unitree_rl_mjlab)。仿真和强化学习使用 [MJLab](https://github.com/mujocolab/mjlab)、[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) 和 [RSL-RL](https://github.com/leggedrobotics/rsl_rl)。
- 深度相机、深度预处理和视觉楼梯编码器改编自 RoboParty 的 P-BFM 组件。 [P-BFM 源码](https://github.com/Roboparty/P-BFM)
- 楼梯相机几何参考 [PROOF](https://syw-robotics.github.io/proof-loco/)。
- 沟壑地形与两阶段训练参考 [Extreme Parkour 发布实现](https://github.com/chengxuxin/extreme-parkour)。

仓库附有 [Apache 2.0 许可证](LICENCE)。改编的深度组件和 Extreme Parkour 材料保留其署名与 **CC BY-NC 4.0** 条款，相关材料受非商业使用限制。 [深度组件署名与许可](docs/third_party/Depth-Components-NOTICE.md) · [Extreme Parkour 许可证](docs/third_party/Extreme-Parkour-LICENSE.txt)
