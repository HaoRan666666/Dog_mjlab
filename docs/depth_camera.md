# Go2 深度观测

`Unitree-Go2-Stairs-Depth` 自动启用深度相机，将深度历史经逐帧共享 CNN 接入 Actor。Critic 保留原观测，训练继续使用 RSL-RL PPO，不使用 GRU。原 Flat、Rough、Stairs 任务继续使用无相机的原生环境。

## 代码组织

| 文件 | 职责 |
| --- | --- |
| `src/perception/depth_camera.py` | 保留 P-BFM 原文件名及完整实现：内参、光学射线、安装随机化、传感器配置工厂 |
| `src/perception/instinct_direct_depth.py` | P-BFM 深度转换、预处理和历史；复用 RP1 噪声，增加当前帧缓存与部分 reset 支持 |
| `src/perception/depth_observation.py` | MJLab 初始化、reset/step 后更新深度及输出观测 |
| `src/perception/environment.py` | 为视觉任务选择适配环境，其余任务使用原生环境 |
| `src/tasks/velocity/config/go2/stairs_depth.py` | Go2 相机安装参数、视觉任务及 PPO 配置 |
| `src/tasks/velocity/rl/depth_encoder.py` | 逐帧共享 CNN 及 RSL-RL Actor 接口 |

不再保留早期独立相机分支、单独的 `depth_processing.py` / `depth_history.py` 或 `depth_runtime/` 子目录。旧 `--enable-depth-camera`、`--depth-camera.*` 参数和 `env.depth_camera` 接口已移除；使用独立视觉任务开启相机。历史阶段的测试结果保留在 [早期报告](reports/DEPTH_CAMERA_MIGRATION_REPORT.md)，不代表这些旧接口仍可使用。

## 使用命令

在项目根目录执行：

```bash
uv run python scripts/train.py Unitree-Go2-Stairs-Depth \
  --env.scene.num-envs 16 --agent.max-iterations 2 --agent.run-name stairs_depth

uv run python scripts/play.py Unitree-Go2-Stairs-Depth \
  --checkpoint-file 'logs/rsl_rl/go2_stairs_depth/<run>/model_1.pt' \
  --num-envs 1 --viewer viser --no-export
```

Play 可加 `--gamepad` 控制速度命令。旧无视觉 checkpoint 使用原 `Unitree-Go2-Stairs` 播放，不可直接加载到视觉任务。当前采用 2 帧、23×44（H×W）深度输入；旧 8 帧视觉 checkpoint 的 Actor 输入层尺寸不兼容，需重新训练。

相机参数由 `stairs_depth.py` 中的 `go2_depth_config()` 指定，训练配置保存在 `params/env.yaml` 的 `pb_depth` 字段。Play 使用任务配置；checkpoint 不自动恢复相机参数，修改配置后须保证训练与播放一致。

## 实时深度图

播放时添加 `--show-depth-images`，在 Viser 页面展开 **Depth images**：

```bash
# 使用已有无视觉楼梯策略行走，同时观察深度图
uv run python scripts/play.py Unitree-Go2-Stairs \
  --checkpoint-file pretrained/go2_stairs/2026-11-18_model_29999/model_29999.pt \
  --num-envs 1 --viewer viser --no-export --show-depth-images

# 无模型时检查相机；零动作仅用于预览
uv run python scripts/play.py Unitree-Go2-Stairs-Depth \
  --agent zero --num-envs 1 --viewer viser --show-depth-images
```

面板显示完整 27×48 无噪声射线深度作为参考、带噪处理后的当前 23×44 图像，以及 2 帧历史中的选定帧（尺寸均为 H×W）。灰度固定为 0 米黑、2.5 米白，无效命中在加噪前映射白色；绿色边框标记裁剪区域。图像按最近邻放大，显示刷新约 10 Hz，感知与控制频率不变。当前处理图与历史共用同一次噪声采样，刷新面板不重新加噪；暂停时图像保持固定。

历史滑块 `0` 为最旧、`1` 为最新；面板同时显示当前环境、延迟与名义帧龄。reset 后历史由首帧填充。可暂停、单步或切换环境对照；勾选 `Show images` 控制显示，添加 `--show-depth-rays` 可同时显示三维扫描线。

原 Flat/Rough/Stairs 任务开启显示时会自动附加相机，但仍加载原任务的策略与观测组，**图像不会输入无视觉模型**；此时面板显示 Camera history。深度任务显示 Actor history，直接读取返回给策略的缓存图像。图像面板只读，不推进传感器、历史或随机状态；仅支持 `--viewer viser` / `auto`。

## 第三视角检查扫描范围

无需 checkpoint，直接使用零动作查看安装和扫描几何：

```bash
uv run python scripts/play.py Unitree-Go2-Stairs-Depth \
  --agent zero --num-envs 1 --viewer viser --show-depth-rays
```

打开终端显示的网址（默认 `http://localhost:8080`）。可先点击 `Pause`，再点击 `Reset Environment`，从侧面和上方旋转观察；需要观察运动过程时恢复播放。零动作仅用于检查，不能代表训练后的行走策略。播放已有视觉 checkpoint 时，在原 Play 命令后添加 `--show-depth-rays` 即可。

- 蓝色线框：完整27×48（H×W）图像的边界像素射线，延伸到光学Z=2.5米的远平面。
- 绿色线框：裁剪后Actor保留的23×44（H×W）区域，即四周各去掉2像素。
- 细射线和圆点：每4像素抽样并补充边界，蓝色为裁掉的区域，绿色为保留区域。圆点表示量程内的实际交点。
- 红色射线：没有在有效光学深度范围内命中；橙色圆点是相机射线起点。

线框是视野范围示意，会延伸到障碍物后方；判断是否穿透应看细射线的终点和命中圆点。只抽样**显示**，实际感知仍计算全部1296条射线。显示当前所选环境的即时扫描，Actor输入历史可能延迟一个控制步。

在 `Depth scan → Show scan` 中开关显示；`Controls → Scene → Debug Viz → Enabled` 也须保持开启。默认启用显示调试，不必修改任务配置。`--show-depth-rays` 支持 Go2 任务和 Viser，原无视觉任务会自动附加仅用于查看的相机；`--viewer auto` 配合该开关会选择 Viser。

实现位于 `src/playback/depth_scan.py`，读取P-BFM安装随机化后实际送入MuJoCo-Warp的世界射线，可视化只读取相机数据，不推进感知或修改PPO。检查时重点看橙色起点是否在机头、视野是否朝前下方、交点是否落在地面/台阶表面，以及绿色区域是否覆盖希望Actor看到的台阶。

## 图像与历史

- Go2 安装：`base_link`，位置 `(0.34, 0, 0.04)` 米，下俯 30°；感知组 `(0,)`，排除父刚体。未修改机器人动力学或物理碰撞规则。
- 原图：27×48（H×W），水平 FOV 87°、垂直 FOV 58°，射线距离转光学 Z 深度。
- 处理：`optical_z_proof_crop2_v1`，四周各裁2像素，得到23×44（H×W）。保持原 RP1 噪声及归一化；无效深度先映射为最远 2.5 米，加噪后进行 3×3 Gaussian 模糊、0～2.5 米归一化和 uint8 量化。
- 历史：7 帧缓存，采样2帧，年龄 `[5,0]`（采样间隔仍为5步/100 ms），旧到新；每回合随机0/1控制步延迟。对应环境 reset 时用新帧填满历史。
- 安装随机化：每回合位置±1厘米，camera_link坐标系 RPY ±[2,10,2]°。
- Actor 图像观测：`obs["depth_image"]` 为 uint8 `[N,2,23,44]`；编码器转float/255，逐帧输出256维后拼接512维，与原135维本体观测融合为647维。Critic仍为777维。

环境在官方最终 forward/sense 后读出深度，不添加物理步；返回观测持有独立副本，后续部分 reset 不会改写已返回样本。

## RP1 图像噪声

默认训练、播放和无视觉模型附加的观察相机都启用噪声。采用 P-BFM 固定提交中 `rp1_24dof.yaml` 选择的 `rp1_pufo` 噪声函数，顺序与参数如下：

| 顺序 | 操作 | 参数 |
| --- | --- | --- |
| 1 | 高斯测距噪声 | 对 0.1～2.5 米像素添加标准差 0.01 米的零均值噪声 |
| 2 | 深度缩放 | 50% 概率；每张图独立采样 0.95～1.05 倍 |
| 3 | 随机卷积 | 50% 概率；3×3 核为标准差 0.01 的高斯采样，中心加 1，再按绝对值之和归一化；零填充 |
| 4 | 坏点与饱和点 | 50% 概率；像素各有 0.2% 概率置为 0 米、0.2% 概率置为 2.5 米 |

后三项各使用一次 batch 级随机门控，与 RP1 相同。随后进行现有模糊和量化，因此点噪声会被平滑，不一定表现为明显的黑白点。噪声现在作用于23×44（H×W）裁剪图，噪声参数、3×3/σ=1模糊和0～2.5米归一化均保持原设置。

`pb_depth.noise_profile` 记录为 `rp1_pufo`，`depth_noise` 记录启用状态。关闭噪声进行对比：训练命令加 `--env.depth-noise False`，播放命令加 `--no-depth-noise`。已运行的进程须重启生效。本次图像/历史规格变更后，旧8帧视觉 checkpoint 不可直接加载；对比无噪声效果时关闭噪声。无视觉策略不接收这些图像。

## 导出接口

Play 默认导出 TorchScript、ONNX 和 `depth_contract.json`。ONNX 输入为 `obs: float32 [1,135]`、`depth_image: float32 [1,2,23,44]`，输出 `actions: float32 [1,12]`；沿用上游固定 batch=1 导出方式。TorchScript 使用 `policy(obs, [depth_image])`，支持批量输入。外部调用统一先将 uint8 图像除以255。元数据中的尺寸和历史配置从运行环境生成。

验证命令与结果见 [冒烟报告](reports/PROOF_CAMERA_SMOKE_REPORT.md)。

## 训练回落排查

视觉 PPO 的 rollout buffer 保留 `depth_image` 的 `uint8` 类型，使采样动作和 PPO 重算时都由 CNN 除以 255。RSL-RL 默认用浮点缓冲区存观测，直接复制会把原始像素变成 `float32 [0,255]`，而编码器会把浮点输入视为已归一化图像。修复在视觉 PPO 适配层，导出接口继续接收归一化的浮点图像。

TensorBoard 的 `Loss/diagnostics/*` 对 rollout 取最多 512 个样本，计算相对于采样时动作分布的更新前后 KL 和 clip fraction。更新前的偏移也可能来自 rollout 中持续更新的本体归一化统计。梯度范数来自实际 optimizer step，记录裁剪后的 CNN、首层卷积权重、Actor 和 Critic 范数。学习率记录实际最小值和最大值。地形指标按本轮结束的回合聚合，分别记录摔倒、可升降级和最高行晋级。最高行晋级可能随机分配到较低地形行。多卡运行时，诊断曲线来自记录日志的 rank。

在服务器上按故障运行的环境数、种子和训练配置建立基线，再逐次改变一个变量。训练轮数需覆盖回落区间。以下环境数和种子是示例，启动器按服务器的环境选择。

```bash
train=(
  bash gpufree_train.sh Unitree-Go2-Stairs-Depth
  --agent.seed 42 --env.scene.num-envs 16 --agent.max-iterations 1600
)
"${train[@]}" --agent.run-name diag_baseline
"${train[@]}" --agent.run-name diag_fixed_terrain --fixed-terrain-level 0
"${train[@]}" --agent.run-name diag_fixed_lr --agent.algorithm.schedule fixed \
  --agent.algorithm.learning-rate 0.000003
"${train[@]}" --agent.run-name diag_zero_depth --env.zero-depth-input True
"${train[@]}" --agent.run-name diag_no_depth_noise --env.depth-noise False
"${train[@]}" --agent.run-name diag_no_actor_norm --agent.actor.obs-normalization False
```

固定地形锁定零起始行号，并保留地形列类型。可补一组锁定服务器发生回落前的代表性行。固定学习率示例低于上游自适应下限 `1e-5`，具体对照值应参考服务器基线的实际学习率。全零深度保留 CNN、输入形状和相机更新。关闭图像噪声后，安装随机化、帧延迟和模糊继续生效。归一化对照只关闭 Actor 的本体观测运行统计。

## 来源与许可

两个感知模块来自 [RoboParty/P-BFM](https://github.com/Roboparty/P-BFM/tree/2aa985ac50162e446532d1e7231f81902c221e49)，固定提交 `2aa985ac50162e446532d1e7231f81902c221e49`。相机几何实现与 RP1 噪声函数保持原样；深度处理模块增加了可独立选择的噪声配置、当前帧缓存和选择性 reset，避免显示或自动 reset 重复采样。许可为 **CC BY-NC 4.0**，见 [完整许可证](third_party/P-BFM-LICENSE.txt)。Go2 配置及 MJLab 环境连接在源文件外完成。

没有复制 RealSense 硬件采集、G1 状态同步或深度到地形网格的模块。CNN 位于任务的 RL 目录；保留 P-BFM 逐帧共享结构，按用户要求不使用其 GRU。PPO 适配不等于完整复现 P-BFM 训练算法。具体差异和验证边界见 [视觉移植报告](reports/PBFM_DEPTH_REPRODUCTION_REPORT.md)。
