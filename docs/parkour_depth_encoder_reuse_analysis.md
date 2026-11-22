# 台阶 Depth CNN + GRU 在 Gap Student 蒸馏中的复用分析

审计基准为 `Dog_mjlab_parkour` 的 `feat/extreme-parkour-reproduction` 分支、HEAD `a187d82c7450033f8b5358aacbe033ff45db2106`，项目使用 MJLab `1.4.0`、RSL-RL `5.2.0` 和 PyTorch `2.7.1`。官方对照固定为 Extreme Parkour `d2ffe27ba59a3229fad22a9fc94c38010bb1f519`。本次读了源码和已存在的 checkpoint，在 CPU 内存中核验参数与推理形状。没有启动仿真、PPO 或蒸馏，也没有导出模型。[项目依赖 L13](../pyproject.toml#L13) · [锁定版本 L1610](../uv.lock#L1610) · [官方提交](https://github.com/chengxuxin/extreme-parkour/commit/d2ffe27ba59a3229fad22a9fc94c38010bb1f519)

**结论。** 台阶相机接线与图像缓存可以复用。台阶完整 CNN + GRU 也能作为独立视觉模块使用，并增加 `256→34` 输出头，但它的 GRU 每次从零状态处理深度栈。官方 Parkour 使用当前 proprio 融合和跨相机帧持续的 `GRU(32,512)`。如果以保留官方视觉结构为优先，应复用相机基础设施，单独实现官方视觉网络和 Student rollout，严格深复制现有 Gap Teacher Actor 兼容权重。台阶 `GRU(256,256)` 的权重适用于保留这组形状的复用方案。[台阶编码器 L26](../src/tasks/velocity/rl/depth_encoder.py#L26) · [官方视觉模型 L6](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/modules/depth_backbone.py#L6)

## 1. 实际调用链和模型结构

1. `Unitree-Go2-Stairs-Depth` 由 `VelocityOnPolicyRunner` 注册。`unitree_go2_stairs_depth_env_cfg()` 从现有台阶任务复制配置，附加 `pb_depth` 和 `depth_image` 观测组。Runner 选择 `StairsDepthActor` 和 `StairsDepthPPO`，Actor 接收 `actor` 与 `depth_image`，Critic 只读取 777 维 `critic`。`VelocityOnPolicyRunner` 不覆写父类训练循环。 [注册 L10](../src/tasks/velocity/config/go2/__init__.py#L10) · [环境及 Runner 配置 L32](../src/tasks/velocity/config/go2/stairs_depth.py#L32) · [Runner L4](../src/tasks/velocity/rl/runner.py#L4)
2. 通用 Train 和 Play 都用 `make_env()`。识别 `DepthObservationEnvCfg` 后构建 `DepthObservationEnv`，将相机射线传感器加入 Scene。父环境 forward/sense 完成后，该适配器更新深度缓冲并将独立的 `uint8` 快照返回到 `obs["depth_image"]`。 [环境工厂 L6](../src/perception/environment.py#L6) · [接入相机 L35](../src/perception/depth_observation.py#L35) · [观测快照 L62](../src/perception/depth_observation.py#L62)
3. `StairsDepthActor` 从样例 `obs["depth_image"].shape[1:]` 取帧数、高和宽，把 `SharedFrameDepthEncoder` 注册在 RSL `CNNModel.cnns["depth_image"]`。RSL 将归一化的 135 维本体向量与 256 维视觉向量拼接，再执行策略 MLP。视觉编码器的接口只有 `forward(depth)`，当前 proprio 与图像在末端融合。 [Actor L79](../src/tasks/velocity/rl/depth_encoder.py#L79) · [RSL 融合 L107](../.venv/lib/python3.11/site-packages/rsl_rl/models/cnn_model.py#L107) · [台阶历史 L35](../src/tasks/velocity/config/go2/stairs.py#L35)

| 台阶视觉层 | 真实配置 | 默认单帧或序列输出 |
|---|---|---|
| `frame_cnn.0` | Conv2d `1→16`，`3×3`，stride 1，padding 1，ReLU | `16×23×44` |
| `frame_cnn.2` | Conv2d `16→32`，`3×3`，stride 2，padding 1，ReLU | `32×12×22` |
| `frame_cnn.4` | Conv2d `32→64`，`3×3`，stride 1，padding 1，ReLU | `64×12×22` |
| `frame_cnn.6` | 构造时确定分箱的自适应平均池化 | `64×2×4` |
| `frame_projection.1` | Flatten 后 `Linear(512,256)`，ReLU | 每帧 256 维 |
| `gru` | 单层、单向、带 bias、`batch_first=True`，`input_size=hidden_size=256` | `[N,2,256]` 送入 GRU，取最后一层的 `[N,256]` 隐状态 |
| Actor 后融合与输出 | 135 维本体经 `EmpiricalNormalization` 后与视觉 256 维拼接。ELU MLP `391→512→256→128→12`，训练接 Gaussian 分布 | 12 维关节动作。视觉模块本身没有 34 维输出头 |

视觉网络共 **549,376** 个可训练参数。帧数是时间维。两帧先变为 `[N×2,1,23,44]` 走同一份 CNN，所以首层卷积只接 1 个输入通道。当前实现的视觉输出为 256 维，历史报告中某些旧版本列出的 512 维不能用于本版本的迁移。[分箱 L10](../src/tasks/velocity/rl/depth_encoder.py#L10) · [网络 L43](../src/tasks/velocity/rl/depth_encoder.py#L43) · [时序 L59](../src/tasks/velocity/rl/depth_encoder.py#L59) · [策略隐层 L10](../src/tasks/velocity/config/go2/rl_cfg.py#L10)

**PPO 与 Rollout Storage。** RSL rollout 在 `torch.inference_mode()` 里调用 Actor、用采样动作步进环境，按步保存前一观测。默认 RolloutStorage 为观测建浮点缓存，`StairsDepthPPO.__init__()` 将 `depth_image` 显式换为 `uint8`。`add_transition()` 用 `copy_` 写入，更新时用普通随机 mini-batch，展平 rollout 时间轴与环境轴，单个样本中的两帧仍随样本保留。PPO 用历史图像重新跑 Actor，梯度从策略目标穿过后融合 MLP、GRU 和 CNN。当前没有 Teacher 标签、视觉特征回归或 yaw loss。[采样 L81](../.venv/lib/python3.11/site-packages/rsl_rl/runners/on_policy_runner.py#L81) · [uint8 适配 L7](../src/tasks/velocity/rl/depth_ppo.py#L7) · [存储 L142](../.venv/lib/python3.11/site-packages/rsl_rl/storage/rollout_storage.py#L142) · [随机批次 L222](../.venv/lib/python3.11/site-packages/rsl_rl/storage/rollout_storage.py#L222) · [PPO 重算 L197](../.venv/lib/python3.11/site-packages/rsl_rl/algorithms/ppo.py#L197) · [反传 L286](../.venv/lib/python3.11/site-packages/rsl_rl/algorithms/ppo.py#L286)

**Play。** `scripts/play.py` 从同一任务加载环境配置，根据 `depth_image` 组识别视觉策略，使用 `strict=True` 加载 Actor 并取得确定性推理策略。Viewer 在 `torch.no_grad()` 下逐次调用；显示面板读取已有深度快照。Play 的 `--depth-noise` 选项会设置噪声开关，当前默认开启。训练和 Play 调用同一个视觉 forward，策略动作采样和场景随机化可以因模式而不同。[播放 L90](../scripts/play.py#L90) · [加载与导出 L187](../scripts/play.py#L187) · [Viewer L282](../.venv/lib/python3.11/site-packages/mjlab/viewer/base.py#L282) · [深度面板 L25](../src/playback/depth_images.py#L25)

## 2. 深度输入、分辨率与 Warp

- **台阶输入契约。** 环境输出 `uint8 [N,2,23,44]`，范围 `[0,255]`。Encoder 把 `uint8` 转为 float32 并除以 255，浮点输入只转为 float32，调用者须已归一化到 `[0,1]`。浮点 `[0,255]`、米制深度或含 NaN 的浮点张量都不会被 Encoder 自动校正。默认 `27×48` 射线相机裁掉上、下、左、右各 2 像素。相机装在 `base_link` 的 `(0.34,0,0.04)` 米，下俯 30°，FOV 为 `87°×58°`。 [相机 L16](../src/tasks/velocity/config/go2/stairs_depth.py#L16) · [Encoder 归一化 L59](../src/tasks/velocity/rl/depth_encoder.py#L59)
- **量化与无效像素。** 射线距离乘光轴方向分量得到光学 Z。PROOF 分支把负值、非有限值等无效射线映射到 2.5 米，并裁剪到 `[0,2.5]`。随后裁边、按配置施加 RP1 PUFO 噪声、用 `3×3` Gaussian 模糊、再裁剪并按 `round(255 × Z/2.5)` 量化。无效点在加噪和模糊前为最远值，处理后可受邻域或噪声影响。 [光学 Z L169](../src/perception/instinct_direct_depth.py#L169) · [预处理 L271](../src/perception/instinct_direct_depth.py#L271) · [实际调用 L358](../src/perception/instinct_direct_depth.py#L358)
- **尺寸能改，实例有固定尺寸。** Encoder 构造参数允许正帧数、`H≥4`、`W≥8`，forward 校验当前实例的 `F/H/W`，`first_conv_stride=1` 和 `frame_feature_dim=256` 固定。`SharedFrameDepthEncoder(channels=1,height=58,width=87)` 可接 `[N,1,58,87]`。池化重算分箱，仍输出 `64×2×4`，所有现有视觉参数形状可保持。单帧、零初态时 GRU 只做一次时序变换，现有两帧时序信息随之消失。保留 `23×44` 和两帧是维持台阶视觉数据分布的直接方式。 [分箱 L13](../src/tasks/velocity/rl/depth_encoder.py#L13) · [实例形状 L29](../src/tasks/velocity/rl/depth_encoder.py#L29)
- **相机 profile 有独立约束。** `DirectDepthConfig.validate()` 将现有 profile 绑定到输入尺寸、裁边及输出尺寸。PROOF 可以通过新任务配置改为一帧 `23×44`，仍遵循现有裁边；单改 `height/width` 无法让这个 profile 输出 `58×87`。需要新 Student profile 或独立尺寸适配，定义射线尺寸、裁剪/resize、FOV、距离范围和帧时间。把 `23×44` 插值到 `58×87` 可以满足形状接口，空间采样信息仍来自原相机。 [配置检查 L69](../src/perception/instinct_direct_depth.py#L69) · [验证 L96](../src/perception/instinct_direct_depth.py#L96)
- **设备接口可复用。** Warp RayCastSensor 用 `wp.to_torch` 交付设备上的距离，预处理、历史存储和视觉网络都能消费同一设备 Tensor，CNN/GRU 可独立于 Actor 调用。已装的 MuJoCo Warp 有 HFIELD 射线分支，当前 Gap 用原生 heightfield。仍需实测 Student camera 的 group 0、朝向、可视距离及显存。当前运行时含 Python 控制流和设备状态判定，单凭设备张量接口无法推断其可被同一个 CUDA Graph 捕获或保证帧率。本次实测限于 CPU 编码器和 Actor。 [MJLab RayCast L749](../.venv/lib/python3.11/site-packages/mjlab/sensor/raycast_sensor.py#L749) · [HFIELD L896](../.venv/lib/python3.11/site-packages/mujoco_warp/_src/ray.py#L896) · [Gap L111](../src/terrains/extreme_parkour_gap.py#L111)

## 3. GRU 状态、时序和梯度

| 问题 | 当前台阶任务 | 官方 Parkour Student |
|---|---|---|
| GRU 状态 | 每次调用 `self.gru(sequence)` 省略 `h0`，PyTorch 为批内每个环境分别从零开始。只在这次两帧序列内累积，无跨控制步的持久状态。RSL Actor 继承 `is_recurrent=False`，`get_hidden_state()` 返回 `None`。 | `GRU(32,512)`，持久的 `hidden_states` 形状 `[1,N,512]`，黏在 Depth Encoder 上。每次有新图像时送一个时间步并更新各环境对应的状态。 |
| 观测更新 | 每个控制步写一帧、重取两帧，再跑 Actor。`history_skip_frames=5` 是两帧相隔 `100 ms`，不是相机每 5 步才出图。返回年龄为 `[5+d,d]`，每回合 `d∈{0,1}`，缓存 7 帧。台阶适配器没有单独的 `new_frame` 条件或保持视觉 latent 的分支。 | 相机每 5 步更新，通常为 `100 ms`。初始化取缓冲最新帧，环境出图时把两帧缓冲的倒数第二帧传给 `infos["depth"]`。当它为 `None`，循环保留前一次视觉 latent 和 yaw，继续运行 Student Actor。 |
| reset 和部分 reset | `_reset_idx()` 记录对应环境并重采样相机安装。处理深度时用对应新帧填满该环境的图像环及 `_latest`，另采延迟，其他环境保留自己的缓冲。没有跨调用 GRU 状态需要清除。 | 环境有深度缓存初始化逻辑。视觉训练循环没有按 `dones` 清除 Depth GRU 的对应环境行，存在上一回合隐藏状态进入下一回合的风险。 |
| 梯度与 rollout 边界 | rollout 和 Play 都用无梯度推理。PPO 更新从 minibatch 重算固定两帧，梯度覆盖单个栈内两帧，默认没有跨样本、跨 rollout 的 BPTT，故无需额外的持久状态截断。 | Student 前向在视觉 rollout 中保留梯度。Teacher 标签无梯度，Student 动作用脱离图的值步进环境。每轮 `5×24=120` 控制步的动作/yaw loss 联合反传，随后对 GRU 隐状态 `detach().clone()`，保留数值、截断跨轮计算图。 |
| 训练和 Play | 调用同一个 stateless Encoder、同一图像历史机制。TorchScript 的 CNN 包装 `reset()` 是空操作。 | Play 同样遇新图更新视觉、无新图复用，但普通 Play 直接写预测 yaw，视觉训练使用 `delta_yaw_ok` 门控，可能保留真 yaw。持久状态和输入规则需由新 Student 接口显式定义。 |

[台阶 GRU L57](../src/tasks/velocity/rl/depth_encoder.py#L57) · [RSL 状态接口 L121](../.venv/lib/python3.11/site-packages/rsl_rl/models/mlp_model.py#L121) · [深度采样与重置 L371](../src/perception/instinct_direct_depth.py#L371) · [每控制步追加 L79](../src/perception/depth_observation.py#L79) · [官方相机调度 L151](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/legged_gym/legged_gym/envs/base/legged_robot.py#L151) · [官方 rollout L248](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/runners/on_policy_runner.py#L248) · [官方梯度截断 L315](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/runners/on_policy_runner.py#L315) · [官方播放 L150](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/legged_gym/legged_gym/scripts/play.py#L150)

## 4. 32 维地形 latent 与 2 维 yaw 的适配

**官方视觉结构。** 单帧输入 `[N,58,87]`，增加一个图像通道。第一层用 `1→32`、`5×5` 无 padding 卷积和 `2×2` MaxPool，再用 `32→64`、`3×3` 无 padding 卷积，结果为 `64×25×39`。展平经 `62400→128→32` 得图像特征，使用 ELU。随后把特征和当前 proprio 拼接，经融合 MLP `85→128→32`、GRU `32→512`、输出头 `512→34` 和 Tanh。官方 proprio 是 53 维。若保留这套拓扑并接当前 Go2 45 维 proprio，融合输入改为 77。输出前 32 维为视觉地形 latent，后两项乘 `1.5` 后为 yaw。台阶用三层 `3×3` 卷积、ReLU、平均池化，直接将 256 维图像特征送进 GRU，二者的空间和时序设计均不同。[官方 CNN L70](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/modules/depth_backbone.py#L70) · [官方融合 L19](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/modules/depth_backbone.py#L19) · [官方分头 L253](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/runners/on_policy_runner.py#L253)

| 适配路径 | 32D + 2D 如何得到 | 适用范围 |
|---|---|---|
| 保留官方视觉拓扑 | 官方 CNN 生成 32 维，Go2 `77→128→32` 前融合，使用持久的 `GRU(32,512)`，再接 `512→34 + Tanh` | 优先忠实复现，允许按 Go2 proprio 宽度适配。需要专用 `58×87` 相机/预处理契约。 |
| 最大化台阶权重复用 | 原样用台阶 CNN、投影和 `GRU(256,256)`，保留两帧 `23×44`，增加新 `256→34 + Tanh`。若要引入 proprio，可在输出头前融合 45 维；若继续使用旧 GRU 而要求前融合，则新 MLP 必须输出 256 维 | 可做低成本视觉基线。仅增加输出头时不需要 proprio，前后融合的改动都应标注为台阶复用变体。如果在两帧前融合，应明确每帧 proprio 的对齐方式。 |
| 保留台阶 CNN、对齐官方时序 | 复用台阶三层 CNN 和 `512→256` 帧投影，加新 `256→32` 图像适配层，再接 `77→128→32`、新 `GRU(32,512)` 和 `512→34` | 可在 `23×44` 上保留已有空间特征，同时验证官方时序。CNN 部分依然是混合架构。可将帧投影直接换为 `512→32`，此时该层重初始化。 |

**与当前 `ParkourActor` 的兼容性。** `[N,32]` 与现有 `scan_encoder` 的输出槽在形状上兼容，当前 MLP 始终按 `45+32+3+20=100` 拼接。现有 `ParkourActor.get_latent()` 在 L58–67 自己读取 `[45:177]` 并编码，没有官方 `scandots_latent` 参数。Student 需在专用前向把视觉 32 维直接送入这一槽，避免重新通过期待 132 维输入的扫描编码器。两维 yaw 写回 Student 独立 proprio 的 `[6:8]`，不另拼到 100 维末尾。深度前融合先把这两位真 yaw 清零；在可部署分支用视觉 yaw、速度估计和历史 latent，Teacher 标签继续用现有 Teacher 策略。初始化仍在冻结 Teacher 权重加载后深复制兼容 Actor 参数。当前 614 维 Teacher 已省略足端接触，`[41:45]` 属于动作。 [本地 Actor L37](../src/tasks/extreme_parkour/rl.py#L37) · [本地观测 L264](../src/tasks/extreme_parkour/mdp.py#L264) · [官方复制 L498](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/runners/on_policy_runner.py#L498)

**监督与梯度。** 保留上一份分析核实的官方动作向量平均 L2 与新深度帧上的两路 yaw 向量平均 L2。新头需要这两种监督以取得对应含义。官方有效路径并未优化 32 维视觉 latent 对 Teacher scandots latent 的直接回归，32 维通道经 Student 动作损失得到梯度。yaw 写回 Actor 的一支在参考实现中 detach，yaw 输出头由自己的监督项训练。速度 Estimator 和 ROA 历史编码继续使用现有接口。若采用可部署输入，训练、评估和 Play 统一使用估计速度和预测 yaw。[官方实际 loss L299](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/runners/on_policy_runner.py#L299) · [官方联合反传 L325](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/algorithms/ppo.py#L325) · [前次蒸馏审计](student_contact_ablation_analysis.md)

## 5. 权重迁移与文件格式

当前 `Dog_mjlab_parkour` 下已跟踪的台阶 `pretrained/go2_stairs/2026-11-18_model_29999/model_29999.pt` 是盲走 `Unitree-Go2-Stairs`。只读检查确认其 `actor_state_dict["mlp.0.weight"]` 为 `[512,135]`，没有视觉前缀。同一 Git 仓库的主工作树 `/home/xhr/Dog_mjlab` 有 `logs/rsl_rl/go2_stairs_depth/`。其中实际检查了 `2026-11-21_02-29-14_gru_smoke/model_1.pt` 和 `2026-11-21_15-31-14_stage8_legacy_4x1/model_0.pt`，二者保存的视觉键和尺寸都与当前代码匹配。配置记录分别为 2 轮和 1 轮冒烟，权重只证明兼容性，不能证明是成熟的预训练特征。旧目录中有不同视觉结构的文件，应逐个检验键与尺寸。[盲走 checkpoint 说明 L1](../pretrained/go2_stairs/2026-11-18_model_29999/README.md#L1) · [RSL 保存格式 L357](../.venv/lib/python3.11/site-packages/rsl_rl/algorithms/ppo.py#L357)

### 确认的精确映射

从 PyTorch checkpoint 的 `actor_state_dict` 提取 `cnns.depth_image.` 前缀，把前缀去掉后就是独立 `SharedFrameDepthEncoder` 的目标键。表中所有实际核验的参数都是 `torch.float32`。

| 源 key 后缀，前缀统一为 `cnns.depth_image.` | 张量形状 | 目标条件 |
|---|---|---|
| `frame_cnn.0.weight` / `.bias` | `[16,1,3,3]` / `[16]` | 同结构 `frame_cnn.0` |
| `frame_cnn.2.weight` / `.bias` | `[32,16,3,3]` / `[32]` | 同结构 `frame_cnn.2` |
| `frame_cnn.4.weight` / `.bias` | `[64,32,3,3]` / `[64]` | 同结构 `frame_cnn.4` |
| `frame_projection.1.weight` / `.bias` | `[256,512]` / `[256]` | 同样的池化输出和 `512→256`，直接换成 32 维时重初始化 |
| `gru.weight_ih_l0` | `[768,256]` | 单层 `GRU(256,256)` |
| `gru.weight_hh_l0` | `[768,256]` | 单层 `GRU(256,256)` |
| `gru.bias_ih_l0` / `gru.bias_hh_l0` | `[768]` / `[768]` | 单层 `GRU(256,256)` |

分箱、ReLU 与 Flatten 没有可训练参数。只变图像高宽或帧数时，上表参数仍适配。已在 CPU 对上述两个视觉 checkpoint 的 12 个张量逐键验形状并严格加载，`[2,2,23,44]` 和 `[2,1,58,87]` 合成输入均得到 `[2,256]`，`uint8` 输入与同图像除以 255 后的浮点输入一致。此结果验证编码器参数和接口，未验证 `58×87` 的相机前处理或实际过沟效果。[模型形状检查 L29](../src/tasks/velocity/rl/depth_encoder.py#L29)

### 必须重新初始化或分组加载的参数

- `GRU(32,512)` 需要 `weight_ih_l0 [1536,32]`、`weight_hh_l0 [1536,512]` 以及两个 `[1536]` bias。台阶 GRU 的四个张量都无法原样迁入。若保留 256 维隐藏状态而只把 GRU 的输入改为 32，`weight_ih_l0` 仍需新建，原 recurrent 矩阵和 bias 仅在门布局、激活和隐藏尺寸一致时做显式迁移。更换输入域后效果仍需验证。[台阶 GRU L57](../src/tasks/velocity/rl/depth_encoder.py#L57) · [官方 GRU L24](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/modules/depth_backbone.py#L24)
- 新融合 MLP、新 `256→32` 适配层、`256→34` 或 `512→34` 输出头均需初始化。严格官方 CNN 首层权重为 `[32,1,5,5]`，与台阶首层不匹配。官方第二个卷积 `image_compression.3` 与台阶 `frame_cnn.4` 恰好都有 `[64,32,3,3]`，其前级的卷积、池化和激活不同。可将这对作为单独 warm-start 实验，主复现应完整初始化官方 CNN。官方 FC `[128,62400]` 和 `[32,128]` 无直接对应的台阶权重。[官方 CNN L76](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/modules/depth_backbone.py#L76)
- 台阶 Actor 首层 `[512,391]` 和当前 Gap Teacher 的 `[512,100]` 不匹配。后层即使同形也属于另一策略。Gap Student 的 Backbone、速度估计器和 History Encoder 应由匹配的 Gap Teacher 复制。台阶 Actor 的本体归一化、Gaussian、Critic 和优化器状态使用不同的训练契约，本方案的视觉迁移列表不包含它们。 [台阶融合 L107](../.venv/lib/python3.11/site-packages/rsl_rl/models/cnn_model.py#L107) · [Gap Actor L37](../src/tasks/extreme_parkour/rl.py#L37)

### 严格校验和导出边界

对完整同构视觉模块，以下是可以在后续实现中复用的校验方式。若只迁移 `frame_cnn` 和 `frame_projection`，分别按这两个子模块各自的前缀提取、检查并 `strict=True` 加载。缺键、多键、形状、dtype 或有限性任一不符均报错。避免把形状相近的权重静默跳过，记录来源 checkpoint 与所有迁移、新建参数。

```python
checkpoint = torch.load(source_path, map_location="cpu", weights_only=True)
prefix = "cnns.depth_image."
source = {
    key.removeprefix(prefix): tensor
    for key, tensor in checkpoint["actor_state_dict"].items()
    if key.startswith(prefix)
}
expected = target_encoder.state_dict()
if source.keys() != expected.keys():
    raise ValueError({"missing": sorted(expected.keys() - source.keys()),
                      "unexpected": sorted(source.keys() - expected.keys())})
for key, target in expected.items():
    value = source[key]
    if value.shape != target.shape or value.dtype != target.dtype or not torch.isfinite(value).all():
        raise ValueError(f"Invalid source tensor for {key}: {value.shape}, {value.dtype}")
target_encoder.load_state_dict(source, strict=True)
```

当前 PyTorch 训练 checkpoint 用 `actor_state_dict`。TorchScript 是使用 `ModuleList` 保存子 CNN 的独立推理模块，签名为 `forward(Tensor obs_1d, Tensor[] obs_2d) → Tensor`，不适合作为同名 PPO checkpoint 恢复。ONNX 以批量 1 导出 `float32 [1,135]` 和 `float32 [1,2,23,44]`，导出 dummy 图是 float，外部应先把 `uint8` 除以 255。已在内存中严格加载实际 `gru_smoke` Actor，确认其 CPU eager 与已有 TorchScript 对同一输入的 12 维动作一致，已有 ONNX 通过 `onnx.checker`，包含一个 GRU 节点。没有运行 ONNX 推理。新时序 Student 需要自己的导出接口，显式传入与返回 GRU 状态及适当的更新/重置语义。当前 `scripts/play.py` 为视觉任务写入的 135 维和 256 维说明是台阶专用，Student 应使用自己的元数据。 [JIT 包装 L163](../.venv/lib/python3.11/site-packages/rsl_rl/models/cnn_model.py#L163) · [ONNX 输入 L233](../.venv/lib/python3.11/site-packages/rsl_rl/models/cnn_model.py#L233) · [Play 元数据 L205](../scripts/play.py#L205)

## 6. A–D 复用判断

| 类别 | 明确判断 |
|---|---|
| **A. 可以原样复用的代码** | `make_env`、`DepthObservationEnv`、Warp RayCast 相机、reset/step 后取快照的机制。若保留台阶 `23×44` 图像契约，可直接使用现有相机预处理和深度环形缓存。独立 `SharedFrameDepthEncoder` 可用于两帧 stateless 视觉基线。 |
| **B. 需要适配后复用的代码** | Student 独立相机配置与相机更新信号。要用 `58×87` 需在预处理边界接入另一个契约。台阶逐帧 CNN 和平均池化可作为混合视觉前端。`StairsDepthPPO` 的 `uint8` 保存思路适合有图像重算的 buffer，Stock PPO、普通随机 mini-batch、台阶 Runner 与固定尺寸 Play 导出不适合作为官方蒸馏实现。 |
| **C. 可以迁移的预训练权重** | 同构台阶视觉模型可严格迁移表中 12 个参数。保留 CNN 路径而采用官方 GRU 时，只选择同构 CNN 及匹配的帧投影。当前找到的匹配文件都是冒烟模型。全官方结构无需依赖台阶视觉权重，Student Actor 从 Gap Teacher 加载并深复制。 |
| **D. 必须新实现的功能** | Gap Student 注册和冻结 Teacher 标签、独立视觉头及前融合、直接注入 32 维 latent 的 Actor 分支、Student 动作驱动的在线蒸馏和两项 loss。官方时序方案还需维护每环境 GRU 状态、无新图缓存、部分 reset、rollout `detach`、训练/Play/评估/导出统一调用路径。 |

## 7. 最小侵入式移植与建议测试

1. **新建 Student 任务边界。** 以 `src/tasks/extreme_parkour/config.py` L47 的场景构造和 L95 的 Teacher Runner 配置为参照，独立注册 Student 并附加相机。复用 `src/perception/depth_observation.py` L35/L62 的射线接线与快照。严格复现主实验时选择官方拓扑和单帧 `58×87` 的 Student 专用 profile，明确 5 步视觉刷新和深度值域。若先做可用性验证，保留 `23×44` 的台阶视觉分支作为单独配置。台阶任务和 Teacher 的配置、奖励、地形保持各自既有契约。 [Gap 配置 L47](../src/tasks/extreme_parkour/config.py#L47) · [相机快照 L62](../src/perception/depth_observation.py#L62)
2. **保持 Teacher 复制边界清晰。** 在 Student runner 读取冻结 Teacher 的 614 维 checkpoint，严格复制兼容 Actor 参数，验证参数独立。视觉编码器单独初始化或迁移。Student 接收的 45 维 proprio、32 维视觉 latent、3 维估计速度、20 维历史编码拼成原来的 100 维。Student 专用前向须在视觉条件下显式使用外部 latent，启动首帧和无新图时均使用自己的图像/缓存策略。 [Gap Actor L55](../src/tasks/extreme_parkour/rl.py#L55) · [Teacher 导出 L81](../src/tasks/extreme_parkour/rl.py#L81)
3. **把官方时序作为 Student 状态管理。** 对视觉更新/回合重置分别维护掩码，先移除已终止环境的隐藏状态与旧 latent，再使用对应的新首帧。无新图只运行 Actor，跨 rollout 在更新后 detach。无状态台阶版本保留栈内 GRU 逻辑。两种实验分别记录时序合约。仿效上游时保持 Teacher `no_grad`、Student 动作可反传分支和送模拟器的 detached 分支。 [官方采样 L248](https://github.com/chengxuxin/extreme-parkour/blob/d2ffe27/rsl_rl/rsl_rl/runners/on_policy_runner.py#L248)

| 建议测试 | 验证点 |
|---|---|
| 形状、值域与设备 | 分别测 `[N,2,23,44]` 与 `[N,1,58,87]` 的明确入口。用同一图像的 `uint8` 与归一化浮点比对输出。禁噪声时用已知平面和 gap 位置验证光学 Z、miss 到远裁剪、裁边、通道顺序及实际 CUDA/CPU 张量位置。 |
| 两帧历史与持续状态 | 带帧编号的假输入验证台阶 `[5+d,d]` 的顺序。Student 使用多环境序列，只 reset 一行、只给另一行新帧，断言各自 hidden、yaw 和 latent 的更新符合规则。单独测 rollout 边界隐藏数值保留与跨段梯度截断。 |
| 权重与输出契约 | 用上表做严格加载，混入旧 naive CNN 权重、形状错的 GRU 权重时要求报错。捕获 Student MLP 输入形状 `[N,100]`、视觉 `[N,32]`、yaw `[N,2]` 和动作 `[N,12]`，确认复制后 Teacher 参数与原权重逐项一致且存储独立。 |
| 蒸馏梯度与特权信息 | 单小批量检验动作 loss 向 32 维视觉路径回传、yaw loss 向预测头回传，Teacher 无梯度。保持图像、历史和状态固定，扰动真实 scandots、真实线速度、真动力学和输入中的真 yaw，可部署 Student 输出应一致；监督目标允许变化。 |
| Play、评估、导出 | 以相同输入与初态对比 eager、TorchScript/ONNX 的动作及下一隐藏状态。包括首帧、连续无新图、部分 reset。之后用固定 terrain seed 与 L0–L9 等级报告六沟成功率和连续跨沟数量，再测深度张量/图像缓存对设备显存和控制帧率的影响。 |
