# Extreme Parkour Stepping Stones Teacher

任务 ID 为 `Unitree-Go2-Extreme-Parkour-Stones-Teacher`。开发位于 `/home/xhr/Dog_mjlab_parkour_stones` 的 `feat/extreme-parkour-stones-teacher` 分支，基于既有 Parkour 提交 `3ff322f`。

## 地形与尺寸

`original_target` 为 L4 目标预设，场地长 7.90 m，最宽处 1.60 m。起终点平台均为 2.40 × 1.60 m。起点为 X ∈ [0.00, 2.40]，终点为 X ∈ [5.50, 7.90]，两者的 Y 均为 [−0.80, +0.80]。两排各五个 0.20 × 0.20 m 桩面，沿 X 交错。下表为左侧先行时的名义局部坐标，单位 m。

| 桩 ID | 桩心 (X, Y) | X 边界 | Y 边界 |
| --- | --- | --- | --- |
| 1 | (2.60, +0.20) | [2.50, 2.70] | [+0.10, +0.30] |
| 2 | (2.90, −0.20) | [2.80, 3.00] | [-0.30, -0.10] |
| 3 | (3.20, +0.20) | [3.10, 3.30] | [+0.10, +0.30] |
| 4 | (3.50, −0.20) | [3.40, 3.60] | [-0.30, -0.10] |
| 5 | (3.80, +0.20) | [3.70, 3.90] | [+0.10, +0.30] |
| 6 | (4.10, −0.20) | [4.00, 4.20] | [-0.30, -0.10] |
| 7 | (4.40, +0.20) | [4.30, 4.50] | [+0.10, +0.30] |
| 8 | (4.70, −0.20) | [4.60, 4.80] | [-0.30, -0.10] |
| 9 | (5.00, +0.20) | [4.90, 5.10] | [+0.10, +0.30] |
| 10 | (5.30, −0.20) | [5.20, 5.40] | [-0.30, -0.10] |

另用 ID 0 和 11 表示起终点平台。起点、终点和桩顶齐平，默认为 Z = 0 m，桩间及侧边底面默认为 Z = −0.10 m，落差为 100 mm。桩面安全区从四边向内缩 4 cm，起终点平台安全区向内缩 2 cm，L4 桩面的有效范围为 0.12 × 0.12 m。`StonesLayout` 提供初始桩心 X、纵向桩心间距、横向偏移、桩长宽、安全边距、支撑顶高和底面高等参数。自定义布局可用 `stones_teacher_env_cfg(curriculum=False, target=...)` 构建。

图纸对照以任务提供的文字尺寸为依据。按后续要求增至十桩及 4.70 m 场地，再将两端平台由 0.80 m 正方形扩为 1.60 m 正方形，场地延长至 6.30 m，本次再沿 X 各加长 0.80 m。桩列保留十桩交错拓扑。每个地形块生成时以相同概率选择首桩在左侧或右侧，再为每根桩的 前进方向 X 从 [−0.05, +0.05] m、垂直于前进方向的左右方向 Y 从 [−0.02, +0.02] m 独立均匀抽样。同一块地形在多个回合间复用。按默认每级一列的配置，同一级环境使用同一份采样布局。两个 100 mm 俯视标注的具体测量端点仍待原图确认。垂直落差取用户确认的 100 mm，默认平面坐标和安全边距为仿真设定。

### Box 和 Heightfield

复用 MJLab 地形生成器负责挂载静态地形、布置课程和设置环境原点。从同一组矩形可生成 0.02 m 的二维 Heightfield 或静态 Box。以 L4 的名义桩 1 西边缘为例，射线从局部 (2.495, +0.20) 下探，Heightfield 返回 −0.025 m，Box 返回 −0.10 m。两个后端在桩心都返回 0 m。正式任务选用 Box，保留垂直边，地形生成器记录每块地形实际生成的桩心，Scandots 和落脚判定按当前地形列与课程等级读取同一组矩形边界。

每个 MJLab 地形块在支撑区域四周带 1.8 m 的底面缓冲，供机器人附近的 Scandots 采样。7.90 × 1.60 m 是实际支撑区外廓。起终点和十个桩面彼此分离。

- [地形俯视图和侧投影](reports/extreme_parkour_stones/stones_geometry.png)
- [Scandots 位置、支持面及底面](reports/extreme_parkour_stones/stones_scandots.png)
- [逐点坐标和 Actor 值](reports/extreme_parkour_stones/scandots.csv)
- [坐标、边界和验证数据 JSON](reports/extreme_parkour_stones/scandots_summary.json)

## Teacher 契约和导航

Actor 614D 依次为 Proprio 45D、Scandots 132D、真速度 3D、特权动力学 4D 和历史 430D。Critic 647D，Actor 主干输入 100D，关节位置动作 12D。复用 Parkour PPO、ROA、速度 Estimator、History Encoder 及 Go2 控制，动作默认缩放 0.25，仿真及策略步长分别为 0.005 s 与 0.02 s。训练默认随机初始化，checkpoint 加载校验 Stones 任务标识。

起点的根位置 X 为 1.20 m。沿 +X 的中心线给出当前和下一目标的相对 yaw，以及 0.3–0.8 m/s 前进速度。默认前两个航点在 X = 1.95 和 2.75 m，末航点位于终点平台中心 (6.70, 0.00) m。航点沿用 Gap 的推进规则。机身根部的水平位置进入当前航点 20 cm 半径时累计计时，累计超过 0.10 s 后推进。在 50 Hz 策略步频下，累计六次 20 ms 采样后于下一步推进。完成末航点时结束回合，按 Gap 的方式标为 `time_out` 类终止。到达、通关和每桩访问分别记录，通关要求同一回合完成十桩有效落脚与末航点。评估的 `timeout` 字段记录 16 s 时限事件。

跌倒或离开赛道会终止回合。判据包括横滚或俯仰绝对值大于 1.5 rad、根低于顶面 0.25 m、越过纵向或横向边界的缓冲，或足端在任一物理子步承载于低处底面。时限为 16 s。起点中心至末航点覆盖区前缘 4.50 m，以最低指令速度 0.30 m/s 直行约需 15 s。

## Scandots 验证

保留 Gap Teacher 的 12 × 11 点阵，步距 0.15 m，按根四元数的 yaw 分量旋转。策略每 5 步刷新，reset 时立即刷新。高度是从当前课程地形的世界坐标变换回局部坐标后查得的绝对顶高。Actor 通道计算为 `clip(root_z - 0.30 - height, -1, 1)`。

下表为旧版 10 cm 目标桩的历史测量。下表是种子 1 生成的第一列地形的实际桩面采样计数。起点、各桩前方及终点共 12 个姿态，分别在两个地形列上复测。两列使用各自的几何。CSV 包含第一列中每个姿态的全部 132 点。

| 姿态 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 底面点数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 起点 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 33 |
| 接近桩 1 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 96 |
| 接近桩 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 120 |
| 接近桩 3 | 1 | 0 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 127 |
| 接近桩 4 | 0 | 1 | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 128 |
| 接近桩 5 | 0 | 0 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 128 |
| 接近桩 6 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 131 |
| 接近桩 7 | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 0 | 1 | 0 | 124 |
| 接近桩 8 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 0 | 0 | 105 |
| 接近桩 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 94 |
| 接近桩 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 73 |
| 终点 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 33 |

3,168 个采样的 Scandots 高度与编译后的 MuJoCo Box 垂直射线结果一致，最大高度差为 0。两套环境的局部采样坐标最大差为 1.19 × 10⁻⁷ m，另有单元测试确认课程切换引起的 X 原点变化。根高度 0.42 m 时，顶面和底面的观测值分别约为 0.12 和 0.22，裁剪后仍可区分。

另对 27,189 个解析姿态做点阵相位扫描，yaw 为 −45° 到 +45°。纳入统计的桩心位于机身坐标前方 0.15–0.90 m、横向 ±0.45 m 内。L4 示例布局漏采 23,275 / 41,773 次，约 55.72%。课程 L0 示例布局的结果是 0 / 41,257。桩面缩小到 10 cm 后，15 cm 步距的扫描点对姿态更敏感。运动中的实际漏采频率和观测刷新影响有待正式 rollout 复核。

## 接触和 Reward

MJLab ContactSensor 只读 Go2 四个足端碰撞 geom 对静态地形的接触，每足保留四个最强接触槽。一个桩顶落脚需要同时通过以下检查。

- 接触存在，法向力至少 2 N，足端指向地形的法向 Z 分量 ≤ −0.8。
- 接触点距顶高不超过 1.5 cm，足球底部距顶高不超过 3 cm。
- 足端中心和物理接触点的 XY 都落在该桩安全区内。

桩顶落脚使用每个策略步最后一个物理子步的接触数据。回合内按桩 ID 去重，用于统计已访问桩数并判定成功。底面承载逐物理子步检查，短暂踩底后抬脚也会触发终止。物理实测覆盖每根桩上的真实 Go2 足端法向支撑、桩间底面、空中、桩侧、边沿以及机身和小腿碰撞。另用十一个足端大小的载荷球在 MuJoCo Warp 中自由下落，十球稳定在各桩顶，一球稳定在 −0.10 m 底面。

| Reward | 权重 | 计分 |
| --- | ---: | --- |
| `motion` | 1.0 | 沿目标方向按 min(实际投影速度, 指令速度) / (指令速度 + 1e−5) 跟速，权重 1.5。复用 Gap 的航向、垂直速度、横滚俯仰角速率、加速度、动作变化、力矩、姿态和足端绊碰项及其权重。乘策略步长后计入总分 |
| `illegal_body_contact` | −0.015 | 每步每个接触力超过 2 N 的非足端碰撞组 |
| `feet_edge` | −1.0 × 策略步长 | 仅 L4， 每只接触足的 XY 落在支撑面内、安全区外，每步扣 0.02。桩面边带宽 4 cm，起终点平台边带宽 2 cm。 |
| `fall` | −0.25 | 每次跌落或出界终止 |

四项加权求和后统一取非负下界。TensorBoard 的 `Episode_Reward/parkour` 记录最终奖励，`Metrics/parkour/reward/` 下记录各项截断前的贡献。落脚、终点和跌落继续用于回合统计、终止或课程判定。

## Curriculum

| 关卡 | 方桩边长（m） | 名义排中心 Y（m） | 起终点各自邻接桩的 X 净空（m） |
| --- | --- | --- | --- |
| L0 | 0.320 | ±0.22 | 0.0100–0.1100 |
| L1 | 0.290 | ±0.19 | 0.0050–0.1050 |
| L2 | 0.260 | ±0.20 | 0.0200–0.1200 |
| L3 | 0.230 | ±0.20 | 0.0350–0.1350 |
| L4 | 0.200 | ±0.20 | 0.0500–0.1500 |

五级均保持场长、平台尺寸和十桩交错。L0 为保证完整扰动范围内桩面彼此分离，左右排中心设为 ±0.22 m，首末桩心各向桩列内部移 0.02 m，名义 X 步距约为 0.2956 m。其余等级的名义 X 步距为 0.30 m。所有训练环境从 L0 开始，成功后升一级，访问少于两桩时降一级，关卡上限为 L4。L4 直接复用 `original_target`。Play 和评估使用按种子生成的 L4 目标地形，并关闭课程回调。

## CPU 验证记录

实测环境为 MJLab 1.4.0、MuJoCo 3.8.1、MuJoCo Warp 3.8.1、Warp 1.12.0、RSL-RL 5.2.0 和 PyTorch 2.7.1。五级课程与随机地形的验证使用本 worktree 的 `.venv`。

- 单元与回归测试共 35 项通过，包括 15 项 Stones 与 20 项既有 Gap Teacher / Student 测试。盲走台阶和带深度台阶也分别完成了多环境 reset 和 12 步零动作，观测及奖励有限。已核对既有任务源码与 Gap Teacher 权重校验和。
- 正常训练入口在 4 个 CPU 环境下从随机初始化完成 4 次 PPO 更新，共 384 transitions。首轮 value、surrogate、estimator、history 和 ROA 正则项分别为 0.001648、−0.085635、0.565157、1.126860 和 1.203737。正则权重仍处于既有 warm-up，为 0。训练测试确认 Actor、Critic、Estimator、History Encoder 梯度有限且参数发生更新。训练运行启用了 NaN guard。
- 通过 checkpoint 完整加载、优化器状态恢复、Actor 推理，以及拒绝缺少 Stones 标记的 checkpoint 检查。实际输出位于 `logs/rsl_rl/go2_extreme_parkour_stones_teacher/2026-11-25_02-00-46_stones_five_level_jitter_smoke/`。
- 使用按旧判定训练的 `model_21000.pt` 在五级随机化引入前复测 Gap 航点逻辑。固定 0.5 m/s 指令的 5 个 CPU 回合均提前触发跌倒或离场，最高访问 9 根桩。MuJoCo 场景单元测试生成了 2 个航点和 132 个 Scandots 标记。
- 正式通关率、训练收敛、CUDA 和大规模环境吞吐尚待验证。

待参数验证包括图纸两个 100 mm 的测量端点、奖励系数、桩面 4 cm 和平台 2 cm 安全边距、2 N 接触阈值、Scandots 刷新频率及课程晋升速度。

## 训练、Play 和评估

以下命令从该 worktree 根目录运行。新建的本地环境先执行 `uv sync --locked`。

```bash
TASK=Unitree-Go2-Extreme-Parkour-Stones-Teacher

# 单 GPU，从随机权重开始完整训练
CUDA_VISIBLE_DEVICES=0 ./run_train.sh "$TASK" \
  --env.scene.num-envs 6144 --agent.max-iterations 50000 --enable-nan-guard True

# CPU smoke test
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 ./run_train.sh "$TASK" \
  --env.scene.num-envs 4 --agent.max-iterations 4 \
  --agent.run-name stones_smoke_cpu --enable-nan-guard True

# 选择一次 Stones 训练保存的模型
STONES_CKPT=logs/rsl_rl/go2_extreme_parkour_stones_teacher/2026-11-25_02-00-46_stones_five_level_jitter_smoke/model_3.pt

# Play，固定目标地形和 0.5 m/s 前进速度指令
./run_play.sh "$TASK" --checkpoint-file "$STONES_CKPT" --viewer native --no-export --speed 0.5 --terrain-level 2

# 固定目标评估，记录到达率、完整通关率、逐桩访问率和每回合进度
./scripts/run_python.sh scripts/eval_extreme_parkour_stones_teacher.py \
  --checkpoint-file "$STONES_CKPT" --num-envs 8 --episodes 32 --speed 0.5 \
  --output "$(dirname "$STONES_CKPT")/fixed_target_eval_32.json"

# 重建几何和 Scandots 报告并与编译几何射线核对
MPLBACKEND=Agg ./scripts/run_python.sh scripts/eval_extreme_parkour_stones_teacher.py \
  --device cpu --inspect-dir docs/reports/extreme_parkour_stones

# Stones、Gap Teacher 和 Gap Student 单元与集成回归
./scripts/run_python.sh -m unittest discover -s tests -p 'test_extreme_parkour_*.py' -v
```
