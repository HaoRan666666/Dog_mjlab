# Extreme Parkour Gap Student 视觉蒸馏

基线是 Extreme Parkour 官方 Phase 2 固定提交 `d2ffe27ba59a3229fad22a9fc94c38010bb1f519`，移植到当前 Go2 Gap Teacher 环境。Student 通过独立脚本运行，沿用 Teacher 的六沟壑地形、控制、奖励、终止、课程和随机化。参考 [官方训练循环](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27ba59a3229fad22a9fc94c38010bb1f519/rsl_rl/rsl_rl/runners/on_policy_runner.py#L215-L291)。

## 文件与职责

| 文件 | 职责 |
| --- | --- |
| [`src/parkour_student/environment.py`](../src/parkour_student/environment.py) | Student 专用 Warp 深度配置、浮点预处理、帧缓存和 reset 标记 |
| [`src/parkour_student/policy.py`](../src/parkour_student/policy.py) | 官方视觉网络、Actor 注入、yaw 逻辑和逐环境 GRU 状态 |
| [`src/parkour_student/checkpoint.py`](../src/parkour_student/checkpoint.py) | Teacher 严格读取、Student 格式与输入契约、原子保存及校验 |
| [`src/parkour_student/training.py`](../src/parkour_student/training.py) | Student 在线采样、Teacher 动作监督、联合 Adam 更新和续训校验 |
| [`scripts/extreme_parkour/gap/train_student.py`](../scripts/extreme_parkour/gap/train_student.py) | 训练、保存和续训入口 |
| [`scripts/extreme_parkour/gap/play_student.py`](../scripts/extreme_parkour/gap/play_student.py) | Viser、MuJoCo native 和 headless 播放，可固定速度与等级 |
| [`scripts/extreme_parkour/gap/eval_student.py`](../scripts/extreme_parkour/gap/eval_student.py) | 固定 L0–L9 的六沟壑评估 |
| [`tests/test_extreme_parkour_gap_student.py`](../tests/test_extreme_parkour_gap_student.py) | 观测、梯度、时序、checkpoint 和仿真相机回归 |

## 数据流

```mermaid
flowchart TD
  Env["Go2 Gap 环境当前状态"] --> Raw["Actor 原始观测 614D"]
  Env --> Depth["Warp 深度 N × 1 × 58 × 87"]
  Raw --> Teacher["冻结 Teacher，真实 scandots / 速度，历史编码"]
  Raw --> Proprio["45D proprio，视觉分支清零 yaw"]
  Depth --> Vision["CNN → 77→128→32 融合 → GRU 512 → Tanh 34D"]
  Proprio --> Vision
  Vision --> Terrain["32D 视觉地形 latent"]
  Vision --> Yaw["2D yaw × 1.5"]
  Raw --> Student["Student Actor，45 + 32 + 3 + 20 = 100D"]
  Terrain --> Student
  Yaw --> Gate["训练门控替换，预测 yaw detach"]
  Gate --> Student
  Student --> Action["12D 动作"]
  Action -->|"detach 后控制下一步"| Env
  Action --> Loss["动作 L2 + 新帧 yaw L2"]
  Teacher --> Loss
  Yaw --> Loss
  Raw -->|"真实 yaw 标签 6:8"| Loss
  Loss --> Adam["Adam 更新 Student Backbone、History Encoder 和视觉网络"]
```

| 原始 Actor 切片 | 内容 | Teacher 标签 / Student 动作 |
| --- | --- | --- |
| `[0:45]` | 当前本体含 `[6:8]` 两个航点 yaw | Teacher 原始值。Student 视觉分支置零 yaw，动作分支按运行模式替换 |
| `[45:177]` | 132D scandots | Teacher 编码为 32D。Student 同一槽位传入 32D 视觉 latent |
| `[177:180]` | 机身 XYZ 线速度 ×2 | 默认训练、Play 和评估取仿真真值 |
| `[180:184]` | 4D 真实动力学参数 | 两个 Actor 的蒸馏前向均走 History Encoder |
| `[184:614]` | 10×43 历史，由旧到新 | 各自的 History Encoder 输出 20D，本体历史已去掉两个 yaw 和足端接触 |

完整 Teacher Actor 权重通过键、形状、dtype、有限值校验后严格加载。冻结 Teacher，再深复制到 Student，参数初值相同且存储独立。Student Backbone 和 History Encoder 从动作损失更新。复制的 Velocity Estimator 保持冻结。Scan Encoder、Privileged Encoder 和 Gaussian 分布参数保留在 Student checkpoint 中，动作路径绕过它们。Teacher 对 Student 访问的每个状态给出确定性标签。动作损失的梯度经 32D 视觉 latent 回到 CNN 和 GRU。

视觉网络顺序为 Conv2d(1, 32, 5) → MaxPool2d(2) → ELU → Conv2d(32, 64, 3) → ELU → Flatten(62400) → Linear(128) → ELU → Linear(32) → ELU。视觉特征和 45D 本体拼成 77D，经 Linear(128) → ELU → Linear(32) 融合，进入单层 GRU(32, 512)，最后由 Linear(512, 34) → Tanh 输出。参考 [官方视觉网络](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27ba59a3229fad22a9fc94c38010bb1f519/rsl_rl/rsl_rl/modules/depth_backbone.py#L5-L91)。

单次 rollout 默认 120 控制步。每轮用动作与 Teacher 标签的逐样本 L2 范数均值，加上新深度的 yaw L2 范数均值。Adam 学习率为 `1e-3`，裁剪 Student Actor 梯度到全局范数 1.0，视觉梯度做有限性检查。参考 [官方损失](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27ba59a3229fad22a9fc94c38010bb1f519/rsl_rl/rsl_rl/algorithms/ppo.py#L296-L305) 与 [官方训练配置](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27ba59a3229fad22a9fc94c38010bb1f519/legged_gym/legged_gym/envs/base/legged_robot_config.py#L340-L365)。

## Yaw 与特权信息

`GapCommand.compute()` 每 5 个控制步更新 `target_yaw - base_yaw`，当前和下一航点均采用原始带符号差值，reset 行从新航点与机身姿态刷新。训练从当前 Actor 观测 `[6]` 计算门控。小于 0.6 时将 `[6:8]` 都替换成分离梯度后的预测，等于或大于 0.6 时保留两项真实 yaw。负值小于 −0.6 也走预测分支。Yaw 标签取同次前向的真实 `[6:8]`，新帧才计入损失。参考 [官方环境的 yaw 更新与门控](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27ba59a3229fad22a9fc94c38010bb1f519/legged_gym/legged_gym/envs/base/legged_robot.py#L134-L144) 和 [观测构造](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27ba59a3229fad22a9fc94c38010bb1f519/legged_gym/legged_gym/envs/base/legged_robot.py#L347-L385)。

普通 Play 和评估始终使用视觉 yaw。训练门控为 False 时依赖仿真中的真实航点。默认的三种模式还依赖真实机身速度。Play 和评估可用 `--use-estimator` 切换为复制的速度估计器。该开关保留原有速度缩放，估计器输入包含 Student 预测的 yaw。该估计器原先在 Teacher PPO 中用真实 yaw 训练，切换后的精度、硬件相机、状态同步、导出和实机效果仍需验证。参考 [官方 Play](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27ba59a3229fad22a9fc94c38010bb1f519/legged_gym/legged_gym/scripts/play.py#L140-L158)。

## 与官方 Phase 2 的适配差异

| 项目 | 当前做法 |
| --- | --- |
| Go2 输入 | 继承已训练模型的 614D Actor 契约与 100D Backbone。45D 本体使用投影重力，足端接触维度已从当前和历史 Actor 观测剔除 |
| 相机后端 | 用 Go2 根部 Warp 碰撞几何射线替代 Isaac Gym 渲染深度，取地形 group 0，避免基座前方外形进入射线图。两种后端的遮挡和像素值可能不同 |
| 相机标定 | 新训练相对机身固定向下俯视 30°。保留 106×60 原始采样、水平 FOV 87° 和机身偏移 `(0.27, 0, 0.03)` m。垂直 FOV 由宽高比推导 |
| 深度预处理 | 射线欧氏距离转光轴 Z，未命中用 2 m，裁到 0–2 m，去掉底部 2 行、左右各 4 列，双三次插值到 58×87，再做 `z / 2 - 0.5`。裁切在插值之前，因此边缘可微量越出标称值域。PyTorch 双三次插值使用 `align_corners=False` 且关闭 antialias，按官方发布时期的张量默认值处理 |
| 采样 | 对 Actor 可见的相机图每 5 个控制步更新，50 Hz 控制下为 10 Hz，使用双帧缓存中上一帧。底层 MJLab sensing 仍随控制步调用。reset 行立即用新一集首帧填满缓存并更新 GRU，避免跨集使用旧图 |
| 循环状态 | 显式维护每环境的 `[1,N,512]` 隐状态和 34D 输出。部分 reset 只重置相应行。每轮反传后同时 detach 隐状态和旧视觉输出 |
| 训练环境与步数 | 原训练地形继续使用当前项目的 40 列，默认 192 并行环境及每轮 120 控制步。CLI 默认 5000 轮，可通过 `--iterations` 指定 |
| 初始化及恢复 | 首步从 reset 观测计算带符号门控。Student checkpoint 检查相机、维度、yaw 和速度契约，续训要求原始 Teacher 文件内容的 SHA-256 和相同蒸馏配置。恢复参数和优化器后从新仿真 episode 开始 |

相机对照见 [官方相机配置](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27ba59a3229fad22a9fc94c38010bb1f519/legged_gym/legged_gym/envs/base/legged_robot_config.py#L84-L101) 和 [官方深度缓冲](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27ba59a3229fad22a9fc94c38010bb1f519/legged_gym/legged_gym/envs/base/legged_robot.py#L148-L186)。

## 训练

以下命令在仓库根目录运行。示例使用已验证的 Teacher 权重，正式实验可替换为选定的兼容 checkpoint。默认并行数为 192。GPU 显存预算较紧时可用示例的 32 环境起跑，其余参数仍使用基线设置。

```bash
TEACHER=logs/rsl_rl/go2_extreme_parkour_gap_teacher/2026-11-23_02-03-30_gap_teacher_stairs_dr/model_1700.pt
STUDENT_RUN=logs/rsl_rl/go2_extreme_parkour_gap_student/gap_phase2

./scripts/run_python.sh scripts/extreme_parkour/gap/train_student.py \
  --teacher-checkpoint "$TEACHER" --device cuda:0 --num-envs 32 \
  --steps-per-env 120 --nconmax 48 --iterations 5000 --log-dir "$STUDENT_RUN"
```

默认每 100 轮及最后一轮写入 `model_<迭代>.pt`，每轮写入 `metrics.jsonl`。续训在同配置下追加 `--resume "$STUDENT_RUN/model_5000.pt"`，将 `--iterations` 设为大于 5000 的目标值，`--log-dir` 指定新的运行目录。

新训练使用固定俯视 30°。续训、播放和评估从 Student checkpoint 恢复相机标定，旧 checkpoint 沿用原来的 0° 标称角及 ±5° 安装随机化。

新训练可用 `--depth-noise` 启用深度图像噪声，配置记录为 `depth_noise`。续训、播放和评估沿用 checkpoint 中记录的噪声设置。

## 播放

```bash
STUDENT=logs/rsl_rl/go2_extreme_parkour_gap_student/gap_phase2/model_5000.pt

./scripts/run_python.sh scripts/extreme_parkour/gap/play_student.py \
  --checkpoint-file "$STUDENT" --device cuda:0 --viewer viser --show-depth-images \
  --speed 0.65 --terrain-level 4
```

固定等级时只生成一块该等级赛道。未指定等级时播放场景每个等级生成一块。速度单位 m/s，省略 `--speed` 时沿用 Gap 命令采样范围。Viser 默认端口为 8080。无显示或浏览器时可使用 `--viewer headless --steps 200`。

`--show-depth-images` 在 Viser 的 **Depth images** 面板中显示原始射线深度、最新预处理帧和 **Actor input (58×87)**。Actor input 来自策略实际读到的缓存，包含一帧相机延迟。灰度转换只用于页面显示。

追加 `--show-depth-rays` 可在 3D 场景中显示当前相机的抽样射线，通过 **Depth scan → Show scan** 开关控制。蓝色轮廓是完整视野，绿色轮廓是保留的裁剪区域，红色射线表示在有效深度范围内未命中。

## 六沟壑评估

```bash
./scripts/run_python.sh scripts/extreme_parkour/gap/eval_student.py \
  --checkpoint-file "$STUDENT" --device cuda:0 \
  --num-envs 40 --columns 40 --levels 0 1 2 3 4 5 6 7 8 9 \
  --episodes-per-level 40 --seed 42 --output "$STUDENT_RUN/eval_seed42.json"
```

评估固定难度，从原任务统计读取各级完整六沟壑成功率、连续跨越均值、至少跨过 `n` 条的比率以及完成全部航点的比例。整体六沟壑成功率按 episode 数加权。每条沟按原任务判定。四足均曾在对岸触地且机身越过沟缘后，按沟的顺序累计。落地稳定性是评估附加指标，定义为确认跨沟后 0.2 s 内未触发姿态或高度失败的比例。观察窗口未结束就超时或完成赛道的样本按删失单独计数。分母为零时输出 `null`。

## 验证

```bash
OMP_NUM_THREADS=2 ./scripts/run_python.sh -m unittest discover \
  -s tests -p 'test_extreme_parkour_gap_*.py' -v
```

测试覆盖视觉和 Actor 的全链路维度、真实扫描与动力学通道隔离、Teacher 参数复制与隔离、动作和 yaw 的梯度分配、门控四类边界、真值 yaw 标签、GRU 更新及截断、真实相机延迟与部分 reset、Student 动作实际驱动环境，以及 checkpoint 和 Adam 状态校验。

已通过 20 个回归测试，其中 7 个 Student 测试和 13 个既有 Teacher 测试。实际 `model_1700.pt` 严格加载成功，深复制参数值逐项相同，存储独立。与两轮蒸馏后的 checkpoint 对比，Backbone 和 History Encoder 权重发生变化，复制的 Estimator、Scan Encoder、Privileged Encoder 和动作分布参数保持逐项一致。

CPU 冒烟测试用 4 个环境、1 列地形，每轮 120 个控制步。第 2 轮保存后重新读取 Student 与 Adam 状态，再完成第 3 轮。FPS 是每秒完成的环境控制步数，包含反向传播。所有记录中的损失和梯度为有限值。该次测试使用 CPU，CUDA 峰值显存字段为 `null`，正式 CUDA 显存和吞吐尚未实测。

```bash
OMP_NUM_THREADS=2 ./scripts/run_python.sh scripts/extreme_parkour/gap/train_student.py \
  --teacher-checkpoint "$TEACHER" --device cpu --num-envs 4 --columns 1 \
  --steps-per-env 120 --nconmax 48 --iterations 2
```

| 轮次 | 动作 L2 | Yaw L2 | 门控 True | 新帧标签数 | CPU FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.91817 | 1.04074 | 100.00% | 96 | 101.5 |
| 2 | 5.55594 | 3.03365 | 72.92% | 97 | 98.8 |
| 3（恢复） | 7.74217 | 1.62757 | 87.50% | 96 | 108.6 |

播放验证使用 L4 和 0.55 m/s。Headless 真值速度路径跑了 25 步，Estimator 路径跑了 6 步，本机回环地址的 Viser 跑了 5 步。评估入口以两轮 checkpoint 运行 L0–L9，每级 1 个 episode。完整六沟壑成功率、平均跨越数和航点完成率均为 0，落地稳定性因样本数为零返回 `null`。该结果记录的是冒烟 checkpoint 的行为，正式训练后的收敛与成功率尚待测量。
