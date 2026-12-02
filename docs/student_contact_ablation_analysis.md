# Gap Student 足端接触屏蔽只读分析

审计对象为 `Dog_mjlab_parkour` 分支 `feat/extreme-parkour-reproduction`，HEAD 为 `a187d82c7450033f8b5358aacbe033ff45db2106`（`调整机身姿态观测项`）。审计开始时 `git status --porcelain=v1 --untracked-files=all` 为空。官方对照固定为 Extreme Parkour `d2ffe27ba59a3229fad22a9fc94c38010bb1f519`。以下结论来自源码和 Git 历史，未运行环境、训练、测试或 checkpoint 加载。[官方提交](https://github.com/chengxuxin/extreme-parkour/commit/d2ffe27ba59a3229fad22a9fc94c38010bb1f519)

**当前仓库只有 Gap Teacher。它的 614 维 Actor 已经省略四足接触，接触真值只进入 647 维 Critic 和环境自己的奖励、统计逻辑。** 因此当前分支没有可直接加开关的 Student、Student checkpoint 复制路径或蒸馏损失。要做“Teacher Actor 仍读真值、Student 同位置置零”的对照，需要先确定一个确实读接触且与 Student 同构的冻结 Teacher。Git 中可核实的本地候选是 `6c06ff1` 的 647 维 Teacher 代码，实际 checkpoint 的来源和形状仍需核实。[当前任务注册 L8](../src/tasks/extreme_parkour/__init__.py#L8) · [当前观测 L264](../src/tasks/extreme_parkour/mdp.py#L264)

## 1. 当前入口与实现范围

| 对象 | 当前仓库证据 |
|---|---|
| Gap Teacher | ID 为 `Unitree-Go2-Extreme-Parkour-Gap-Teacher`。任务将 `teacher` 和 `critic` 分给 `ParkourActor` 与普通 MLP Critic，算法是 `ParkourPPO`，运行器是 `ParkourRunner`。 [任务 ID L25](../src/tasks/extreme_parkour/config.py#L25) · [RL 配置 L95](../src/tasks/extreme_parkour/config.py#L95) · [注册 L8](../src/tasks/extreme_parkour/__init__.py#L8) |
| Gap Student | 当前分支无已注册的 ID、入口脚本、核心实现或专用评估器。通用 `run_train.sh` 和 `run_play.sh` 只能选择注册表中的任务。 [任务包导入 L1](../src/tasks/__init__.py#L1) · [训练任务选择 L174](../scripts/train.py#L174) · [播放任务选择 L257](../scripts/play.py#L257) |
| 当前有效入口 | `run_train.sh` 转发到 `scripts/train.py`。训练脚本创建环境和 runner，调用 `runner.learn()`。`run_play.sh` 转发到 `scripts/play.py`，由任务 runner 严格加载 Actor 后取推理策略。六沟评估脚本固定构建 Teacher。 [训练 Shell L4](../run_train.sh#L4) · [训练 Python L95](../scripts/train.py#L95) · [播放 Shell L4](../run_play.sh#L4) · [播放加载 L187](../scripts/play.py#L187) · [评估 L20](../scripts/extreme_parkour/gap/eval_teacher.py#L20) |
| 本地深度任务 | `Unitree-Go2-Stairs-Depth` 使用 PPO，输入为 135 维本体和两帧 `23×44` 深度图，经共享 CNN 和 GRU 产生 256 维视觉特征。它可提供相机接线参考，网络和训练逻辑与官方 Parkour Student 不同。 [台阶任务注册 L10](../src/tasks/velocity/config/go2/__init__.py#L10) · [深度任务 L46](../src/tasks/velocity/config/go2/stairs_depth.py#L46) · [编码器 L26](../src/tasks/velocity/rl/depth_encoder.py#L26) · [观测说明 L85](depth_camera.md#L85) |
| 官方 Phase 2 入口 | 官方任务 ID 是 `a1`，训练与播放各自通过 `--use_camera` 启用视觉分支。训练入口创建 runner 后执行 `learn`，相机模式绑定 `learn_vision`。 [官方注册 L52](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/legged_gym/legged_gym/envs/__init__.py#L52) · [官方训练 L42](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/legged_gym/legged_gym/scripts/train.py#L42) · [官方运行器 L111](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/runners/on_policy_runner.py#L111) |

## 2. 观测切片与历史

下列切片使用 Python 的左闭右开规则，`k=0…9` 表示历史帧，由旧到新。

### 当前 Go2 Gap Teacher Actor

| 614 维张量切片 | 维数 | 实际内容 |
|---|---:|---|
| `[0:3]` | 3 | 机身 XYZ 角速度 × `0.25` |
| `[3:6]` | 3 | 机身坐标系投影重力方向 |
| `[6:8]` | 2 | 当前航点、下一航点相对基座的 yaw |
| `[8:9]` | 1 | 前进速度指令 |
| `[9:21]` | 12 | 关节位置相对默认姿态的偏差 |
| `[21:33]` | 12 | 关节速度 × `0.05` |
| `[33:45]` | 12 | 最近控制步的原始策略动作 |
| `[45:177]` | 132 | `12×11` scandots，`clip(base_z − 0.30 − height, −1, 1)` |
| `[177:180]` | 3 | 机身 XYZ 线速度真值 × `2`，Actor 在部分分支用估计值代替 |
| `[180:183]` | 3 | 基座 XYZ 质心偏移 |
| `[183:184]` | 1 | 四足共享的足端摩擦系数 |
| `[184:614]` | 430 | `10×43` 本体历史，逐帧展平 |

每帧 Actor 历史依次为 `[0:3]` 角速度、`[3:6]` 投影重力、`[6:7]` 前进指令、`[7:19]` 关节位置偏差、`[19:31]` 关节速度、`[31:43]` 动作。`GapCommand.compute()` 先用更新前的历史构建当前观测，再丢弃最老帧并追加当前帧。显式 reset 先清空对应行，构建观测后用当前帧填充该行。常规步在 `episode_length_buf <= 1` 时也重复填充。当前 Actor 的 `[41:45]` 属于动作，历史各帧的 `[39:43]` 也属于动作，均不能作为接触位屏蔽。[维度 L30](../src/tasks/extreme_parkour/mdp.py#L30) · [重置 L174](../src/tasks/extreme_parkour/mdp.py#L174) · [拼接和滚动 L264](../src/tasks/extreme_parkour/mdp.py#L264)

当前接触真值在 Critic 当前帧 `[44:48]`，次序为 `FL、FR、RL、RR`。Critic 历史起始于 `[187:647]`，每帧 46 维，接触是帧内 `[42:46]`，相当于绝对位置 `[229+46k:233+46k]`。环境用净力范数 `> 2 N` 判定接触，取本步与上步的 OR，观测编码为 `±0.5`。内部历史缓存每帧有 49 维，前 46 维是 Critic 历史，最后 3 维是供 Actor 读取的投影重力。Actor 当前拼接和历史拼接都截掉了接触位。共用缓存和物理状态不会把这些位带入 Actor。接触仍可通过真实运动、姿态和关节响应间接反映在可观测信号中。[四足顺序 L26](../src/tasks/extreme_parkour/mdp.py#L26) · [接触生成 L210](../src/tasks/extreme_parkour/mdp.py#L210) · [两组观测 L275](../src/tasks/extreme_parkour/mdp.py#L275) · [切片测试 L179](../tests/test_extreme_parkour_gap_teacher.py#L179)

当前 `ParkourActor` 的 MLP 输入为 `45 本体 + 32 scandots 编码 + 3 线速度 + 20 动力学编码 = 100`。PPO rollout 用 45→128→64→3 的 Estimator，每 20 轮切换为历史编码。PPO 更新使用真速度和特权编码，Estimator 以 `[177:180]` 为 MSE 标签。History Encoder 读 `[184:614]`，重塑为 `10×43`，输出 20 维并对齐特权编码。当前播放、评估和导出使用历史编码和真速度。当前 Actor 的 Estimator 和 History Encoder 均没有直接接触输入。[Actor L37](../src/tasks/extreme_parkour/rl.py#L37) · [PPO L119](../src/tasks/extreme_parkour/rl.py#L119) · [估计器监督 L158](../src/tasks/extreme_parkour/rl.py#L158) · [历史监督 L193](../src/tasks/extreme_parkour/rl.py#L193) · [播放 L241](../src/tasks/extreme_parkour/rl.py#L241) · [导出 L81](../src/tasks/extreme_parkour/rl.py#L81)

### 官方 A1 Phase 2 对照

当前 Go2 分支没有 Student 观测切片。以下是官方代码中两个 Actor 使用的 `753` 维契约，基准不能与当前 614 维或历史 647 维 Go2 契约混用。Student 额外从相机获得深度图，动作前向另有 32 维 `scandots_latent` 参数。[官方尺寸 L40](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/legged_gym/legged_gym/envs/base/legged_robot_config.py#L40) · [官方拼接 L383](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/legged_gym/legged_gym/envs/base/legged_robot.py#L383) · [官方 Actor L159](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/modules/actor_critic.py#L159)

| 753 维张量切片 | Teacher 标签分支 | Student 训练分支 |
|---|---|---|
| `[0:3]`、`[3:5]` | 缩放角速度、roll/pitch | 相同 |
| `[5:6]` | 恒零槽 | 相同 |
| `[6:8]` | 当前和下一航点相对 yaw | 深度融合支路先置零。动作支路按 `delta_yaw_ok` 决定采用视觉预测或真值 |
| `[8:10]`、`[10:11]` | 两个零槽、前进指令 | 相同 |
| `[11:13]` | `env_class != 17` 和 `env_class == 17` | 相同 |
| `[13:25]`、`[25:37]`、`[37:49]` | 关节位置偏差、关节速度、上一步原始动作 | 相同 |
| `[49:53]` | 四足滤波接触，重排后为 `±0.5` | 当前帧和 Depth 融合支路都保留真值 |
| `[53:185]` | 132 个 scandots | 原始 Tensor 仍携带该块。Actor 以外部 32 维视觉特征替代其编码 |
| `[185:188]`、`[188:194]` | 机身 XYZ 线速度 × `2`、六个零槽 | 训练继承真值和零槽 |
| `[194:198]`、`[198:199]`、`[199:211]`、`[211:223]` | 附加质量与三轴质心、摩擦、两组 12 维电机强度偏差 | 原始 Tensor 携带这 29 维，Phase 2 的 `hist_encoding=True` 选择历史编码 |
| `[223:753]` | `10×53` 历史，每帧 `[6:8]` 为零 | 相同，历史接触仍为真值 |

官方历史也是先拼旧缓存、再滚动追加。reset 清对应行，`episode_length_buf <= 1` 时用同一帧填充。每帧接触是 `[49:53]`，全局为 `[272+53k:276+53k]`。环境另外更新 `contact_buf`，实际 `obs_buf` 只拼接 `obs_history_buf`，没有额外拼接那条接触缓存。当前接触的同一份语义进入 Depth 融合 MLP 和 Actor Backbone，历史接触经 History Encoder 再进入 Backbone。三个入口都需要封堵。[官方接触计算 L247](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/legged_gym/legged_gym/envs/base/legged_robot.py#L247) · [官方历史 L415](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/legged_gym/legged_gym/envs/base/legged_robot.py#L415) · [视觉训练 L248](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/runners/on_policy_runner.py#L248)

## 3. 官方实际蒸馏数据流

当前 Go2 Gap 的实际数据流为 `ManagerBasedRlEnv → teacher / critic → ParkourPPO.act → Teacher 动作 → env.step → RSL-RL rollout → ParkourPPO.update`。它训练 Teacher 自身，没有第二条策略或 Teacher 动作标签。下面的图描述官方 Phase 2 真正执行的路径，作为 Go2 移植依据。[当前训练 L95](../scripts/train.py#L95) · [当前 PPO L119](../src/tasks/extreme_parkour/rl.py#L119) · [官方视觉循环 L221](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/runners/on_policy_runner.py#L221)

```mermaid
flowchart TD
    E["环境 obs 753 维和深度帧、delta_yaw_ok"]
    E --> T["Teacher 输入原 obs，有 scandots、真速度和接触"]
    T --> A["act_inference，历史编码，no_grad"]
    A --> Y["12 维 Teacher 动作标签"]
    E --> P["复制当前 proprio，置零两路 yaw，原版保留接触"]
    E --> I["相机有新帧时更新视觉编码"]
    P --> D["Depth CNN + proprio 融合 MLP + GRU"]
    I --> D
    D --> V["32 维视觉特征和 2 维预测 yaw"]
    E --> S["复制完整 obs，原版保留当前和历史接触及真速度"]
    V --> S
    S --> B["按 gate 写入脱离梯度的预测 yaw，运行 depth_actor 和 History Encoder"]
    V --> B
    B --> X["12 维 Student 动作"]
    X --> N["detach 后 env.step，下一状态再由 Teacher 标注"]
    N --> E
    Y --> L["动作向量平均 L2 + 新帧 yaw 向量平均 L2"]
    X --> L
    V --> L
    E --> L
    L --> U["联合 Adam 更新 Student Actor 和 Depth Encoder"]
```

1. **复制与冻结。** 相机模式创建 `deepcopy(actor_critic.actor)`。加载 Teacher checkpoint 后，如果文件没有 `depth_actor_state_dict`，再次把已加载的 Teacher Actor 权重 `load_state_dict` 到副本。若 checkpoint 已含 Student 权重则恢复 Student。Teacher 标签分支用 `torch.no_grad()`，视觉循环不执行 Teacher 的 PPO、Estimator 或历史优化器。Teacher 固定是训练流的实际效果，代码未用 `requires_grad_(False)` 逐个标记 Teacher 参数。 [官方创建 L68](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/runners/on_policy_runner.py#L68) · [官方加载 L498](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/runners/on_policy_runner.py#L498)
2. **视觉与 Actor。** 官方单帧输入高宽 `58×87`，CNN 给出 32 维，经 `32+53 → 128 → 32` 融合 MLP，然后用 512 隐状态的 GRU 和 `512 → 34` 输出头。前 32 维取代地形扫描编码，后两维乘 `1.5` 后作 yaw。默认每 5 个控制步出新帧，中间沿用上一份视觉结果。Student 的 Actor Backbone 与 Teacher 都是 `114 → 512 → 256 → 128 → 12`，114 来自 `53 + 32 + 9 + 20`。 [官方相机 L89](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/legged_gym/legged_gym/envs/base/legged_robot_config.py#L89) · [官方深度模型 L6](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/modules/depth_backbone.py#L6) · [官方 Actor L142](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/modules/actor_critic.py#L142)
3. **采样。** 每步从当前状态求 Teacher 确定性动作标签，然后把 Student 动作 `detach()` 后传给 `env.step`。源码保留预热时用 Teacher 动作步进的分支，`num_pretrain_iter = 0` 使默认从第一轮起使用 Student 动作。因此有 DAgger 式在线采样，Teacher 标注 Student 访问的状态。代码按当前 rollout 拟合，未维护跨轮累计样本集。Phase 1 名为 `update_dagger()` 的历史拟合是另外一条路径。 [官方采样 L238](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/runners/on_policy_runner.py#L238) · [Phase 1 历史拟合 L285](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/algorithms/ppo.py#L285)
4. **损失与优化。** 实际优化 `mean(||a_student − stopgrad(a_teacher)||₂) + mean(||yaw_student − stopgrad(yaw_teacher)||₂)`，两个范数都沿特征维求，yaw 对有新深度结果的采样点计算。动作输入里的预测 yaw 已 `detach()`，动作损失仍经 32 维视觉特征回传到 Depth Encoder。联合优化器包含整个 Student Actor 和 Depth Encoder，实际收到梯度的是 Backbone、Student History Encoder 及深度网络。副本中的 scan 和 privileged encoders 在这条前向旁路，没有梯度。源代码裁剪 Student Actor 梯度。收集的 scandots latent 在有效路径上未参与 loss，latent 回归调用已注释。 [官方优化器 L124](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/algorithms/ppo.py#L124) · [官方损失 L325](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/algorithms/ppo.py#L325) · [实际调用 L299](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/runners/on_policy_runner.py#L299)
5. **`delta_yaw_ok`。** 环境返回 `self.delta_yaw < 0.6`，取当前航点 yaw 差，使用有符号比较，代码未取绝对值。`delta_yaw` 在观测计算里每 5 步刷新。视觉训练起始将 gate 初始化为全真。之后 gate 真时，Student 用预测 yaw 替换 `[6:8]` 两项，假时克隆得到的两项仍是真值。日志记录 gate 真值比例。它控制 Actor 输入，不控制动作步进或 yaw loss 样本筛选。官方普通 Play 和 Evaluate 在此处总是写入预测 yaw。当前 Go2 Gap 只有 `delta_yaw` 张量，未生成或消费名为 `delta_yaw_ok` 的字段。 [上游 gate L151](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/legged_gym/legged_gym/envs/base/legged_robot.py#L151) · [上游刷新 L383](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/legged_gym/legged_gym/envs/base/legged_robot.py#L383) · [上游替换 L264](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/runners/on_policy_runner.py#L264) · [普通 Play L150](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/legged_gym/legged_gym/scripts/play.py#L150) · [当前 Go2 yaw L252](../src/tasks/extreme_parkour/mdp.py#L252)

## 4. Estimator、History Encoder 与特权信息风险

| 模块 | 官方实际行为 | 对屏蔽与部署的影响 |
|---|---|---|
| Velocity Estimator | Phase 1 用当前 53 维 proprio，经 `53→128→64→9` 估计显式量，MSE 标签是 `[185:194]`，即真速度 × 2 和六个零。输入包括 `[49:53]` 接触。Estimator 在 Actor 外，独立保存和加载。Phase 2 `learn_vision` 的 Teacher 和 Student 动作前向均绕过 Estimator，继承真速度。普通 Play 取出 Estimator 后也没有调用。 | 官方 `save_jit.py` 的 `HardwareVisionNN.forward` 会调用已加载的 Estimator，把输出写回显式量槽。若从官方普通 Play 直接比到部署，速度来源不同。若移植时启用 Estimator，必须从同一份屏蔽后的当前 proprio 读取。 [官方构建 L76](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/runners/on_policy_runner.py#L76) · [监督 L214](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/algorithms/ppo.py#L214) · [官方部署 L64](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/legged_gym/legged_gym/scripts/save_jit.py#L64) |
| History Encoder | 两个 Phase 2 Actor 均取最后 `10×53`，逐帧线性编码，经过 1D 卷积后输出 20 维。Actor 深复制使 Teacher、Student 的参数张量独立，Student 副本随动作损失更新。Teacher 原始 `obs` 和 Student 克隆的 `obs` 初始值来自同一帧，Student 深度融合另有 proprio 克隆。 | 仅屏蔽当前四维仍会通过真实历史接触产生动作依赖。History Encoder 保留网络和时间窗口，屏蔽每帧同一组字段。 [历史模型 L43](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/modules/actor_critic.py#L43) · [取历史 L201](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/modules/actor_critic.py#L201) · [克隆输入 L248](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/runners/on_policy_runner.py#L248) |
| 真动力学与真实 scandots | 官方 Student 核心前向固定 `hist_encoding=True` 且传视觉 latent，29 维真动力学和 132 维真 scandots 仍在原始克隆 Tensor 中，模型分别走历史和视觉分支。Teacher 用 scandots 编码、历史编码和真实显式速度。 | 应测试更改这两个特权块不会改变 Student 输出，并防止播放或重置后首帧回退到真实 scandots。 [Actor 分支 L159](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/modules/actor_critic.py#L159) |
| Depth CNN + GRU 和 Backbone | CNN 的图像输入来自相机。图像特征随后与当前 proprio 融合，未经屏蔽的接触值可进入融合 MLP，并通过 GRU 影响后续帧。Backbone 还直接用当前 proprio。视觉训练每轮切断 GRU 计算图，循环中没有按 `dones` 清隐藏状态的调用。 | 屏蔽应覆盖视觉融合与 Actor 前向。干预测试应固定或重放相同隐藏状态，并验证部分 reset。部署的 GRU 状态生命周期必须明确定义并与评估一致。 [融合 L31](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/modules/depth_backbone.py#L31) · [循环和 detach L275](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/runners/on_policy_runner.py#L275) |

其他风险来自部署接口和监督边界。

- yaw gate 为假时，官方训练让 Student 读取只有模拟器才有的航点朝向。官方 Play、Evaluate 直接写预测值。Evaluate 的 `obs_student = obs[:, :n_proprio]` 是视图，随后原地写 yaw。移植后若让 Teacher 标签与该视图共用存储，操作会串改 Teacher 输入。 [上游 Evaluate L147](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/legged_gym/legged_gym/scripts/evaluate.py#L147)
- 官方 `save_jit.py` 导出接收 `obs, depth_latent` 的 Actor 和独立视觉权重。官方 `play.py --use_jit` 的相机分支调用四参数接口并解包两项，不能直接假定两者是同一导出合约。当前 Go2 `ParkourInference` 也是 Teacher 专用，直接读取真速度和 scandots。`scripts/play.py` 的通用视觉导出代码还写死了楼梯的 135 维与 256 维说明。Student 导出需要独立、可自动比对的契约。 [上游导出 L84](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/legged_gym/legged_gym/scripts/save_jit.py#L84) · [上游 JIT Play L137](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/legged_gym/legged_gym/scripts/play.py#L137) · [本地导出元数据 L205](../scripts/play.py#L205)
- 真实接触仍应影响物理、奖励、过沟计数和 Teacher 标签。这是环境与监督信号。实验要隔离的是 Student 感知的直接数据路径。同样姿态、运动、深度和历史下单独改变接触字段，才是可解释的泄漏测试。接触特征由 `±0.5` 变为 `0` 也会造成输入分布变化，这正是消融的一部分。

## 5. 最小修改方案（未实施）

**先确定与冻结 checkpoint 一致的输入契约。** 若沿用当前 614 维 Teacher，Student 可复制当前 Go2 Actor 的兼容权重并接入官方视觉分支，但没有接触槽可屏蔽，打开开关应在配置校验阶段指出不适用。若要求 Teacher Actor 保留接触真值，应先从经验证的 647 维 checkpoint 启动独立 Student 阶段。`git show 6c06ff1:src/tasks/extreme_parkour/mdp.py` 的 L30–38 和 L259–276 核实旧 Actor 使用 48 维当前帧和 `10×46` 历史，其余块与当前 647 维 `critic` 观测同序。旧 Actor 的当前接触 `[44:48]`、历史帧内接触 `[42:46]` 可用作此布局的屏蔽位置，旧 Backbone 输入宽度为 `48+32+3+20=103`。旧 Actor 必须按旧契约独立构建，不能把当前 614 维 `ParkourActor` 直接喂入 647 维 Critic Tensor。历史提交证明了代码结构，未证明某一权重文件可用。[当前形状检查 L37](../src/tasks/extreme_parkour/rl.py#L37) · [当前 Critic 布局 L39](../src/tasks/extreme_parkour/mdp.py#L39)

1. **单一屏蔽入口。** 将拟议布尔字段 `mask_foot_contact` 放在 Student 配置，默认关闭作为对照。运行时先以已验证的契约克隆 Student 当前帧和历史帧，然后把当前接触切片和 `history[..., 接触切片]` 赋值为 `0`。官方契约两处均是 `[49:53]`，历史 Go2 契约分别是 `[44:48]` 和 `[42:46]`。保持列数、顺序、历史时间和 dtype。Teacher 始终从原始张量计算标签，环境缓存由环境自己维护。若部署侧维护 Student 专用历史，应在写入和消费边界保持同一屏蔽语义。不要用观察值是否恰好为 `±0.5` 推断索引。
2. **四个模块使用同一份处理后的数据。** Depth CNN 读取相机，融合 MLP 读取已屏蔽的当前 proprio 副本，按官方做法先清当前两路 yaw。得到视觉 yaw 后，用预测值构建部署一致版的 Student proprio，再把同一份 proprio 交给 Estimator 和 Backbone。History Encoder 只读取已屏蔽的历史。Backbone 拼接当前 proprio、视觉 latent、Estimator 输出和历史 latent。缺少相机帧时按事先确定的初始化规则或上一份视觉输出处理。权重在冻结 Teacher 正常加载后严格复制到同构 Student 模块，独立实例训练，保持官方视觉拓扑、动作与 yaw 损失以及现有 ROA/History Encoder 的角色。
3. **先固定训练和部署共有的输入策略。** 若要求可部署路径一致，应在开关关和开两组共同使用复制来的固定速度估计器、相同速度缩放和纯预测 yaw，真实 yaw 继续作为监督标签。相机更新节奏、初始视觉状态和 GRU reset 规则也在两组间固定。原样保留官方 gate 及真速度仅适合作为模拟器对照，因为硬件没有同一组真值。先取得这种共有基线，再做仅 `mask_foot_contact` 不同的比较。部署导出应固化使用的开关或对配置作版本校验，并由同一观测准备逻辑生成 eager、评估及导出输入。

| 建议落点 | 建议修改位置与边界 |
|---|---|
| `src/tasks/extreme_parkour/__init__.py`、`config.py` | 在现有 L8 注册和 L47/L95 配置旁接入独立 Student 任务、相机和 Student 专用配置字段。现有 Teacher ID 和训练入口可原样作为 Phase 1；消费固定 Teacher checkpoint 时使用明确的独立加载配置。 |
| `src/tasks/extreme_parkour/mdp.py` | 以 L264 的快照和 L313 的读取接口为观测契约锚点。使用核实过的 647 维来源构建兼容接口时，可在 Student 侧读取 L317 Critic 快照并独立复制，避免对 L264 的环境拼接、奖励和地形做全局屏蔽。 |
| Student 专用实现，接入 `src/tasks/extreme_parkour/rl.py` 的现有模型边界 | L37 的 Actor、L119 的 Teacher PPO、L241 的 Teacher 推理可作为对照。将视觉前向、Teacher 权重复制和视觉 rollout 放在 Student 专用模块，复用公共 runner 入口。使统一屏蔽入口在视觉融合之前执行，Student 的推理与训练复用它。官方参考点是上游 `on_policy_runner.py` L248/L498、`depth_backbone.py` L6 和 `ppo.py` L325。 |
| `src/perception/depth_observation.py`、`scripts/play.py`、现有 Gap 评估器 | 相机接线复用 L35 与 L72 的 reset/step 适配。播放 L187 复用任务 runner，L205 的楼梯专用导出元数据需单独处理 Student。评估可复用 `scripts/extreme_parkour/gap/eval_teacher.py` L39 的按级循环与统计；Student 需要自己的策略加载入口和与训练一致的深度环境构造。 |
| `tests/test_extreme_parkour_gap_teacher.py` 与后续 Student 专用测试 | L179 的观测切片和 L279 的部分重置测试作为 Teacher 回归证据。以独立 Student 测试验证屏蔽、复制、特权干预及推理一致性。 |

## 6. 验证与启动命令

**最小测试与观测检查**

1. 冻结 Teacher 加载后，校验 checkpoint schema、Actor 首层宽度、Estimator 输入、History Encoder 单帧宽度。复制完成后逐项比对兼容参数值并确认参数存储独立。单次更新后 Teacher 权重逐项相等，Student 预期有梯度的模块参数可观测到更新。用一步小样本验证实际传给 `env.step` 的是 Student 动作，Teacher 标签无梯度。
2. 用不同标记值填当前接触与十个历史接触块。关开关时保持逐元素相同，开开关时仅这些位置为零。检查输入张量、Teacher 张量和环境历史均未被修改，检查历史顺序、单环境部分 reset 及第一个相机帧。捕获 Depth 融合、Estimator、History Encoder 和 Backbone 的真实输入，分别检查对应的位。
3. **特权干预。** 固定同一深度帧、非接触特征和 GRU 初始状态，分别翻转当前接触、只改最老历史接触、只改最新历史接触。屏蔽模式下，Student 的视觉 latent、yaw、估计速度、历史 latent、动作及下一 GRU 状态应一致。Teacher 调用收到原始接触，Teacher 动作是否变化取决于实际权重与状态。再独立扰动真速度、真动力学、真 scandots 和真航点 yaw。部署版 Student 前向应保持一致，Teacher 标签和 yaw 监督标签允许变化。多步测试应覆盖无新相机帧以及部分 reset，排查 GRU 携带屏蔽前信息。
4. 从同一组观测和相同的递归初态出发，对比 Student 训练采样前向、Play、评估和导出推理的动作及状态转移。复核 12 维动作顺序，至少作一次有限值小批量 smoke。该工作属于后续验证，本次没有执行。

**命令的可用范围。** 当前本仓库没有 Student ID 和 checkpoint 初始化参数，因此没有可执行的 Go2 Student 训练或 Play 命令。以下是未来入口合约的示例，变量中的任务 ID 取后续真实注册值，两个新增训练参数仅是拟议名称。已有 Shell 入口支持按任务注册加载 runner，Play 需由 Student checkpoint 固化屏蔽设置。[现有训练入口 L174](../scripts/train.py#L174) · [现有 Play 加载 L187](../scripts/play.py#L187)

```bash
# 未来 Go2 CLI 合约示例，当前分支尚未注册这些训练参数。
./run_train.sh "$STUDENT_TASK_ID" \
  --agent.teacher-checkpoint-file "$TEACHER_CHECKPOINT" \
  --agent.mask-foot-contact True --env.scene.num-envs 4 --agent.max-iterations 2

./run_play.sh "$STUDENT_TASK_ID" \
  --checkpoint-file "$STUDENT_CHECKPOINT" --num-envs 1 --viewer viser --no-export
```

官方对照仓库有以下原版 A1 命令。它的 `--use_camera` 会改原版场景参数，且 checkpoint 契约与 Go2 不同，只能用于官方对照。示例没有接触屏蔽开关。[官方使用说明](https://github.com/chengxuxin/extreme-parkour/tree/d2ffe27#usage) · [官方相机配置覆盖 L125](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/legged_gym/legged_gym/utils/helpers.py#L125)

```bash
# 在官方仓库 legged_gym/legged_gym/scripts 目录下使用官方 A1 checkpoint。
python train.py --task a1 --exptid "$STUDENT_RUN" --device cuda:0 \
  --resume --resumeid "$TEACHER_RUN" --delay --use_camera
python play.py --task a1 --exptid "$STUDENT_RUN" --delay --use_camera
```

**跨沟评估。** 现有 `scripts/extreme_parkour/gap/eval_teacher.py` 支持 `--seed`、`--levels`、`--columns`、`--episodes-per-level` 和 `--output`，只会构建 Teacher。移植 Student 后，建议保留同一按级协议，对屏蔽开关两组使用相同冻结 Teacher、未见地形种子、等级 L0–L9、列分布、速度命令与相机配置，只让 Student 动作驱动环境。每级记录实际结束回合数、六沟成功率、连续跨沟均值、至少通过 N 道沟的比例和第 8 个 waypoint 完成率。当前六沟成功判据要求每沟四脚先后在对岸的允许区域接触且基座过远沿并高于 `z=0`，与 waypoint 完成率分别报告。接触传感器继续作为评估真值使用。 [评估循环 L39](../scripts/extreme_parkour/gap/eval_teacher.py#L39) · [计数判据 L217](../src/tasks/extreme_parkour/mdp.py#L217) · [回合统计 L389](../src/tasks/extreme_parkour/mdp.py#L389)
