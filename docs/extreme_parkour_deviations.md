# Extreme Parkour Gap Teacher 复现记录

任务 ID 为 `Unitree-Go2-Extreme-Parkour-Gap-Teacher`。本任务把官方混合地形配置替换为 100% `parkour_gap`，运行 Phase 1 的 PPO、显式状态估计器与 ROA，不使用深度图。按当前要求，两岸平台和沟底均为平面，关节控制和动力学随机化使用 Go2 楼梯任务配置。复现基准为官方 `d2ffe27ba59a3229fad22a9fc94c38010bb1f519` 的有效训练路径。论文中的课程描述与发布代码有差异，本任务按代码执行。 [官方版本](https://github.com/chengxuxin/extreme-parkour/commit/d2ffe27ba59a3229fad22a9fc94c38010bb1f519) · [论文](https://extreme-parkour.github.io/resources/parkour.pdf)

## 对齐的训练行为

| 模块 | 官方有效配置与本任务行为 |
|---|---|
| 地形 | `parkour_gap_terrain()`。训练图为 10 行 × 40 列，每个 tile 18 × 4 m，外侧 5 m 平边界，间距 0.05 m 的 XY 栅格，Z 高度单位 0.005 m。出生点为 tile 的 `(1, 2, 0)`，起始平台 2.5 m。每 tile 6 道沟和 8 个 waypoint，沟深 0.2–1.0 m，支撑段基准间距按 0.8–1.5 m 采样后加量化沟宽，横向偏移 −0.4–0.4 m，有效半宽 0.6–1.2 m，保留官方边缘填充。 |
| 难度和课程 | `difficulty = row / 9`，名义宽度 `0.1 + 0.7 × difficulty` m。初始等级均匀取 0–5。终止时用到该赛道原点的 XY 欧氏距离，以 `0.8 / 0.4 × v_cmd × 20 s` 上下阈值升降级。升过顶级后均匀回到 0–9，降级下限 0，保留原列。跌倒或超时同样按上述距离评估。 |
| 指令和航点 | 命令课程关闭时，实际读取 `max_ranges`，纵向速度均匀取 0.3–0.8 m/s，每 6 s 重采样。航点半径 0.2 m，计时器超过 `0.1 s / dt` 时增加索引，计时器允许间歇进入半径。当前和下一航点的相对 yaw 及高度采样每 5 个控制步保持更新一次，yaw 差保留原始减法。 |
| 动作 | 复用 `Stairs` 和 `Stairs-Depth` 的 12 维关节位置控制。目标为 `q_default + 0.25 × action − encoder_bias`，其中 `q_default` 取 Go2 楼梯默认关节姿态。200 Hz 仿真与 50 Hz 策略，髋、大腿、小腿的 Kp/Kd 分别为 20/1、20/1、40/2。每个策略步按环境采样 0/5/10 ms 执行延迟。动作观测仍记录当前策略输出。 |
| 终止 | `abs(roll/pitch) > 1.5 rad`、`base_z < −0.25 m`、回合步数 `> 1000`，或完成第 8 个 waypoint。与官方相同，后两种进入 timeout bootstrap。机身或腿碰撞参与奖励。 |
| 奖励 | 每项乘权重和 `dt=0.02 s` 后求和，再对总和作 `max(0, reward)`。世界系航点方向的投影速度上限是 `v_cmd`，再除以 `v_cmd + 1e-5`。没有增加跳跃、落地、站立或成功奖励。 |
| 观测 | Actor 为 614 维，按 `45 当前本体 + 132 scandots + 3 基座线速度 + 4 动力学量 + 10×43 本体历史` 排列。Actor 当前帧和历史帧都使用机身坐标系的三轴投影重力方向。Critic 为 647 维，姿态输入为 roll、pitch，并包含四足接触状态，取连续两步接触的 OR。当前帧含当前和下一航点的相对 yaw，历史帧省略两路 yaw。单一 Gap 地形上的类别标志恒为 1，两组观测均省略此字段。扫描点取相邻三格最小值，再用相对机身的高度偏移和裁剪。 |
| 网络与 PPO | scandots 编码 `132→128→64→32`，末层 Tanh。特权动力学编码 `4→64→20`，Actor 的 10 帧 43 维本体历史由两层 1D 卷积编码为 20 维 latent。显式估计器 `45→128→64→3`。Actor MLP 输入 100 维，Actor/Critic 隐层 `512/256/128`，ELU，12 个独立可学习标准差初值 1。每轮 24 步，5 epochs、4 minibatches、`lr=2e-4`、目标 KL 0.01、clip 0.2、entropy 0.01、γ 0.99、λ 0.95、梯度范数上限 1。 |
| ROA | rollout 用估计器替代真值显式量，PPO 更新保留真值显式量与特权编码。每 20 轮用历史编码执行 rollout，并另外更新历史 latent 拟合。保留发布代码的 `0→0.1` 正则日程与辅助更新计数。官方 scandot 播放路径使用历史 latent 和真值显式量，本任务的播放及评估沿用该路径。 |
| 动力学随机化 | 复用楼梯任务的启动和定时事件。每个环境的四足共享 `U(0.3,1.6)` 切向摩擦，基座 XYZ 质心偏移各为 `U(−0.05,0.05)` m，编码器偏置为 `U(−0.015,0.015)` rad，基座质量取 Go2 标称值。训练中每个环境每隔 5–6 s 给基座叠加速度扰动，XYZ 线速度范围分别是 `±0.5/±0.5/±0.4 m/s`，角速度范围是 `±0.52/±0.52/±0.78 rad/s`。播放模式关闭定时推扰。4 维动力学观测记录三轴质心偏移和足端摩擦。 |
| 回合初始化 | 初始关节位置为楼梯目标姿态加 `U(0,0.9)` rad，根部保持官方 0.42 m 初始高度及零速度。 |

有效奖励权重为 `tracking_goal_vel +1.5`、`tracking_yaw +0.5`、`lin_vel_z −1`、`ang_vel_xy −0.05`、`orientation −1`、`dof_acc −2.5e-7`、`collision −10`、`action_rate −0.1`、`delta_torques −1e-7`、`torques −1e-5`、`hip_pos −0.5`、`dof_error −0.04`、`feet_stumble −1`、`feet_edge −1`。`parkour_gap` 地形类别为 19，垂直速度代价乘 0.5，姿态代价为零。沟缘代价只在等级大于 3 时生效，并使用官方沿 x 膨胀一格的边缘掩码。 [地形和航点](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/legged_gym/legged_gym/utils/terrain.py#L495-L564) · [环境配置](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/legged_gym/legged_gym/envs/base/legged_robot_config.py) · [奖励与课程](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/legged_gym/legged_gym/envs/base/legged_robot.py) · [PPO 和 ROA](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/algorithms/ppo.py)

官方先把宽度四舍五入成格数，再用 `center − cells//2 : center + cells//2` 切片。两个宽度列均保留，避免把量化后的沟误标成名义宽度。

| 等级 | 名义宽度 m | 栅格切片宽度 m |
|---:|---:|---:|
| 0 | 0.10000 | 0.10 |
| 1 | 0.17778 | 0.20 |
| 2 | 0.25556 | 0.20 |
| 3 | 0.33333 | 0.30 |
| 4 | 0.41111 | 0.40 |
| 5 | 0.48889 | 0.50 |
| 6 | 0.56667 | 0.50 |
| 7 | 0.64444 | 0.60 |
| 8 | 0.72222 | 0.70 |
| 9 | 0.80000 | 0.80 |

## 必要的移植差异

| 项 | MJLab + Go2 处理 |
|---|---|
| 地形碰撞 | 使用 MuJoCo 原生 `hfield`。原始整数高度图与航点仍按发布的 gap 生成逻辑计算，scandots 和 `feet_edge` 从还原的全图读取。PhysX 的网格会平移陡边顶点形成竖壁。原生等距 hfield 在 5 cm 水平栅格之间插值，沟沿因此有窄坡面及 tile 边界末采样延拓。地形高度的垂直边缘接触要按这个物理差异解释。 |
| 平坦表面与随机种子 | 移除高度噪声。每条赛道的栅格只有两种高度，平台为 `z=0`，沟底为量化后的 `z=−depth`。生成器消耗旧粗糙度采样对应的随机数，保持同一 MJLab 地形种子下的沟壑轮廓、深度和航点。 |
| 动力学 | 使用 Go2 质量、惯量、碰撞形状、关节限位和 23.5 / 23.5 / 45 N·m 执行器限幅。力矩相关奖励读取 MuJoCo 的关节执行器力矩 `qfrc_actuator`。动作变化项按相邻两个策略输出的差取范数。MuJoCo 为各机器人碰撞体启用三维接触，足端切向摩擦按楼梯域随机化事件设置，材料混合和求解行为由 MuJoCo 决定。 |
| 接触和物理时序 | Go2 的脚碰撞体和足端 site 位于 calf body，按具名足 geom 查询全局净力，再按具名 site 取足位置。Go2 的 base 和 calf 多个碰撞体先按身体合并后应用官方阈值。躯干长碰撞盒在本任务内沿 x 拆成三个相邻盒，保持外形、质量和显式惯量，以避开 Warp 单个 hfield 碰撞对最多 50 个候选接触的限制。MuJoCo/Warp 足端变换与接触观测可能滞后一个物理子步。重置使用本环境前向计算，不调用 Isaac Gym 版 `reset_idx` 对整批环境额外执行的一次模拟。重置环境的初始 scandots 和 yaw 立即刷新，训练中的正常更新频率仍是 5 步。 |
| 资源与运行 | 仿真采用 MJLab 默认 50 次 CCD。继承旧任务的 500 次 CCD 时，6144 环境仅 EPA face 缓冲就请求约 7.9 GB。8 GB GPU 上，默认大小的 CUDA Graph 也无法分配。本机用 `--env.sim.nconmax 48` 缩小 Warp 跨环境的全局接触缓冲，保留 6144 环境。每个物理子步检查总接触数是否超出分配量。训练日志为本地 TensorBoard，默认 6144 环境、50000 迭代、每 100 迭代保存。单设备运行。 |
| Checkpoint 与恢复 | 使用当前 RSL-RL 格式，并保存两个辅助优化器、学习率、ROA 计数及训练时钟。Actor 当前观测为 614 维，旧 753、659、658、647 和 603 维 checkpoint 无法直接加载。 |
| 成功率统计 | 统计从第一道开始连续通过的沟数。每道要求四脚先后触地在该沟远岸允许区域，基座已过远岸且高于 `z=0`。这个指标只用于日志和评估。官方第 8 个航点的完成率另外记录。训练课程只读官方距离条件。 |

本任务复用 Go2 机器人资源和仓库训练入口。上游移植部分保留 Extreme Parkour 作者署名，适用其仓库许可证。 [上游许可证](third_party/Extreme-Parkour-LICENSE.txt)

## 验证和训练

从项目根目录运行。

```bash
./scripts/run_python.sh scripts/tools/list_envs.py
./scripts/run_python.sh -m unittest discover -s tests -p test_extreme_parkour_gap_teacher.py
./scripts/run_python.sh scripts/tools/visualize_terrain.py Unitree-Go2-Extreme-Parkour-Gap-Teacher --seed 235
```

未指定等级时，播放使用 10 行 × 1 列，每个难度生成一条六沟赛道。地形预览加 `--play` 可查看这一布局。训练和独立评估默认使用 10 行 × 40 列。

播放可用 `--speed` 固定前进速度指令，单位为 m/s。`--terrain-level` 从 L0–L9 选定并加载一条赛道，按同一地形种子保留该等级的沟形和相对航点位置。固定值在回合重置后继续生效。两个参数可以独立使用。

```bash
./run_play.sh Unitree-Go2-Extreme-Parkour-Gap-Teacher \
  --checkpoint-file path/to/model.pt --speed 0.6 --terrain-level 4 \
  --viewer viser --no-export
```

小批量 CUDA PPO 冒烟，含一轮 ROA 历史更新和一轮常规更新。

```bash
./run_train.sh Unitree-Go2-Extreme-Parkour-Gap-Teacher \
  --env.scene.num-envs 16 --agent.max-iterations 2 \
  --agent.run-name cuda_smoke --enable-nan-guard True
```

正式训练使用官方默认 6144 并发与 50000 轮上限。复现官方 README 推荐的第一阶段训练预算时，可显式传入 `--agent.max-iterations 15000`。GPU 缓冲受限时可通过 `--env.scene.num-envs` 降低并发数，PPO 每次更新的总采样量会相应减少。 [官方训练说明](https://github.com/chengxuxin/extreme-parkour/tree/d2ffe27#usage)

```bash
./run_train.sh Unitree-Go2-Extreme-Parkour-Gap-Teacher \
  --env.sim.nconmax 48 --agent.run-name gap_stairs_control --enable-nan-guard True
```

TensorBoard 记录 `Curriculum/parkour/mean_level`、升降级数量和 `L0` 至 `L9` 的累计样本数、六沟成功率及平均连续过沟数。正式模型可在独立种子上固定等级评估，输出各级实际计入的回合数、六沟成功率、通过至少 N 道沟的比例和官方 waypoint 完成率。

```bash
./scripts/run_python.sh scripts/extreme_parkour/gap/eval_teacher.py \
  --checkpoint-file logs/rsl_rl/go2_extreme_parkour_gap_teacher/<run>/model_14999.pt \
  --seed 42 --num-envs 40 --episodes-per-level 100 \
  --output logs/extreme_parkour_teacher/eval_seed42.json
```

CPU 回归测试覆盖等级和宽度、地形射线与高度图坐标、接触力、楼梯控制配置和实际关节目标、动力学事件和特权观测、奖励总和、终止步数、失败回合的官方升降级行为、部分环境重置、PPO 和 ROA 更新、TorchScript 推理。用 8 个 CPU 环境验证了默认推扰触发和两轮 PPO 的数值稳定性。另用同一随机数流，将 10 个等级各 10 张粗糙度叠加前的赛道与官方函数逐数组比对，原始高度格、8 个 waypoint 和脚缘掩码均一致。`--device cpu --columns 2 --num-envs 2 --levels 0 9 --episodes-per-level 2` 可配合冒烟 checkpoint 快速验证评估器。

### 平坦地形验证

六项 CPU 回归测试通过。对地形种子 `235` 的全部 400 条赛道做了前后比对，原始无噪声高度格、2,400 道沟的位置和 3,200 个航点逐项一致。训练进程启动时加载地形，下次启动时使用新版平坦地形。

### 楼梯控制验证

七项 CPU 回归测试通过，包括与 `Stairs` 和 `Stairs-Depth` 对比动作配置、执行器参数、关节默认姿态和编码器偏置，并核对实际关节目标及导出增益。八环境通过正式训练入口完成两轮 CPU PPO 冒烟，共 384 环境步。固定 L0 和 L9 的评估重置也通过。

### 旧粗糙地形版本的本机验证结果

- 六项 CPU 回归测试通过，包含 TorchScript 数值一致性和 ONNX 结构检查。
- 16 环境 CUDA 冒烟训练完成两次 PPO 更新，共 768 环境步。第一轮也完成了显式状态估计器和 ROA 历史编码器更新。
- 用冒烟 checkpoint 评估 L0–L9，每级两回合。评估器成功生成全部等级的 JSON，所有等级六沟成功率和平均连续过沟数均为零。这批样本用于验证统计执行路径，正式训练另行持续运行。 [冒烟结果](../logs/extreme_parkour_teacher/smoke_eval.json)
- 正式运行 `2026-11-22_21-38-29_official_gap_teacher` 启用 6144 环境，并已写出 `model_100.pt`。检查到第 104 轮时完成 15,482,880 环境步，日志没有 NaN、Inf 或接触溢出。 [训练日志](../logs/extreme_parkour_teacher/train.log)
