# stairs_depth 重建与验证报告

日期：2026-11-16。新任务：**`Unitree-Go2-Stairs-Depth`**。配置入口：`src/tasks/velocity/config/go2/stairs_depth.py`。日志：`logs/rsl_rl/go2_stairs_depth/`。

## 当前实现

按用户最新要求，保留 P-BFM 的**逐帧共享 CNN**，不使用 GRU，复用现有训练框架。已移除旧 `src/vision/` 及其中的自定义 PPO、残差 Actor/Critic、速度估计器、辅助损失、额外本体历史和自定义 Runner。

```text
原stairs Actor观测135维 → RSL原生观测归一化 ───────────┐
                                                    拼接2183维
8帧深度 → 共享单帧CNN → 每帧256维 → 旧到新拼接2048维 ─┘
  → 原MLP隐藏层512→256→128 → 12维动作分布

原stairs Critic观测777维 → 原归一化/MLP512→256→128 → Value

RSL-RL原生PPO + 现有VelocityOnPolicyRunner
```

Actor使用一个很小的`CNNModel`子类，只通过原生`cnns`参数注入共享CNN。forward、1D观测归一化、高斯分布、PPO、保存加载、TorchScript/ONNX导出均复用上游接口。没有复制或修改上游PPO源码。

原 `Unitree-Go2-Stairs`、Flat、Rough继续保留。原无视觉模型可在原任务播放。上一版 `Unitree-Go2-Stairs-PBFM-Depth` 已撤销注册，其日志和模型仍保留在 `go2_stairs_pbfm_depth`；与当前网络不兼容，需为新任务重新训练。没有删除现有训练资产。

## P-BFM保留内容和差异

参考本机 `/home/xhr/开源项目/RoboParty/P-BFM`，固定提交 **`2aa985ac50162e446532d1e7231f81902c221e49`**，对应[源码](https://github.com/Roboparty/P-BFM/tree/2aa985ac50162e446532d1e7231f81902c221e49)。采用 `pbfm/agents/presets/fb_depth.py` 指向的 `pbfm/configs/legacy_large.json` 最终配置，非类定义的旧默认值。

### 相机、预处理及历史

| 内容 | 当前实现 |
| --- | --- |
| 射线 | MJLab原生RayCastSensor；64×36，HFOV89.51°、VFOV58.29°，像素中心偏移0.5 |
| 深度 | 射线距离转光学Z；0–2.5m；斜射线range上限按光学Z平面扩展 |
| 无效像素 | 无命中/NaN/Inf/负深度映射2.5m，仅处理图像，不掩盖仿真错误 |
| 裁剪 | 上18、下0、左16、右16，得到18×32；无resize |
| 模糊/量化 | 反射padding，3×3 Gaussian σ=1，Z/2.5×255、round、uint8 |
| 图像噪声 | 最终maxcrop profile不使用旧图像增强；无额外遮挡/噪声 |
| 历史 | 37帧缓存，8个采样年龄 `[35,30,25,20,15,10,5,0]`，旧到新 |
| 延迟/reset | 每环境每回合随机0/1控制步延迟；reset用新图填满对应历史 |
| 安装扰动 | 每回合位置±1cm，camera_link系RPY±[2,10,2]° |
| Go2适配 | base_link，位置(.34,0,.04)，当前下俯30°（早期验证使用25°，后按要求调整）；感知组0、排除父body |

上述处理使用 `src/perception/depth_camera.py` 和 `src/perception/instinct_direct_depth.py`，保留 P-BFM 原文件名与源码实现，数据契约保持。G1原安装位置/碰撞感知组不能直接用于Go2，当前相机参数只改变感知，不修改MJCF或机器人碰撞筛选规则。Go2较低的相机高度配合上半幅裁剪，会限制远处地形可见范围，尚未验证其长期学习效果。

### CNN

| 层 | 参数 | 单帧输出 |
| --- | --- | --- |
| 输入 | uint8转float/255 | 1×18×32 |
| Conv+ReLU | 1→16，kernel3/stride1/padding1 | 16×18×32 |
| Conv+ReLU | 16→32，kernel3/stride2/padding1 | 32×9×16 |
| Conv+ReLU | 32→64，kernel3/stride1/padding1 | 64×9×16 |
| 自适应平均池化 | 输出2×4 | 64×2×4 |
| Flatten、Linear+ReLU | 512→256 | 256 |

CNN参数由所有环境、所有历史帧共享；8帧合并到batch维处理，不当成8个卷积输入通道。固定池化使用与源码相同的区域求平均，针对当前9×16特征图展开，兼容原生TorchScript及ONNX导出。CNN没有BatchNorm、Dropout或残差块。

源P-BFM在逐帧CNN之后使用GRU输出256维；当前按要求直接拼接8×256=2048维。逐帧CNN数值一致，**整个策略不等于P-BFM策略**。

### 策略与训练

- Actor保留原stairs观测135维及其3帧历史、顺序、噪声和缩放。另设`depth_image`组，不把图像套入原本体3帧历史。RSL Actor读取`("actor","depth_image")`，Critic只读取`("critic",)`。
- Actor MLP隐藏层仍512/256/128、ELU，仅输入层因加入深度特征扩展。Critic仍原777维、512/256/128 MLP。
- 本体观测归一化和动作分布使用原RSL实现，不使用上一版额外BatchNorm/tanh/运动潜变量/速度估计器。
- 算法类为原生`rsl_rl.algorithms.PPO`；24步/轮、5 epoch、4 minibatch、gamma=.99、lambda=.95、clip=.2、entropy=.01、lr=.001、desired_kl=.01、max_grad_norm=1，其他参数也与原stairs配置相同。
- 当前参数量：Actor **1,438,616**（含共享CNN），Critic **562,689**。
- CNN直接通过PPO策略目标更新，不再增加速度监督loss。Critic不读取图像，不存在Teacher–Student、DAgger或其他辅助算法。
- 物理步长.005s、decimation4、控制50Hz；动作缩放/PD/延迟、奖励、终止、课程和地形保持原stairs配置。仅新任务默认训练16环境、Play1环境。
- 不再声称复现完整P-BFM FB-CPR-Aux算法或原Actor-Critic结构。

## 文件组织

| 文件 | 用途 |
| --- | --- |
| `src/tasks/velocity/config/go2/stairs_depth.py` | 从原stairs生成深度任务配置；集中Go2相机外参，沿用原PPO配置 |
| `src/tasks/velocity/config/go2/__init__.py` | 注册`Unitree-Go2-Stairs-Depth`，复用VelocityOnPolicyRunner |
| `src/tasks/velocity/rl/depth_encoder.py` | 共享单帧CNN及CNNModel注入适配，无自定义PPO/Runner |
| `src/perception/depth_observation.py` | 相机配置、深度观测函数、最小环境子类，只处理相机生命周期/reset |
| `src/perception/depth_camera.py` | P-BFM原文件完整实现：光学射线、安装随机化及传感器配置工厂 |
| `src/perception/instinct_direct_depth.py` | P-BFM原文件预处理/历史，只有导入路径及来源注释不同 |
| `src/perception/environment.py` | 工厂分派：原无视觉环境或视觉任务适配环境 |
| `scripts/play.py` | 为原生CNN导出的两个输入附加正确说明及相机参数，不重写导出器 |

Train入口与原Runner无须因新任务另写。`src/vision/`和旧`validate_pbfm_depth.py`已移除。复制的RSL更新方法已删除，因此移除对应独立BSD许可证副本/包许可声明；继续使用已安装RSL库。P-BFM派生文件仍保留RoboParty来源、固定提交及`docs/third_party/P-BFM-LICENSE.txt`，适用CC BY-NC4.0；原项目文件仍适用原许可。

## 实际验证

以下为清理前已完成的验证记录。独立验证、相机调试脚本及脚本缓存已按要求删除；日志、模型和验证结果保留。日常训练与播放使用下方的正式入口。

MJLab保持 **1.4.0**，MuJoCo/MuJoCo-Warp3.8.1，Warp1.12.0，Torch2.7.1+cu128，RSL-RL5.2.0，Viser1.1.1。依赖未升级，`uv.lock`未改，`uv pip check`、`uv lock --check --offline`通过。

| 检查 | 结果 |
| --- | --- |
| 共享CNN与原源码同权重对照 | 输出最大误差0；独立加载源码CNN/投影后比较，未经过原GRU |
| 帧独立性 | 改一帧不影响其他帧特征；逆序图像对应逆序特征 |
| 环境输入 | actor `[N,135]`、critic `[N,777]`、depth uint8 `[N,8,18,32]`；输出动作`[N,12]`、V`[N,1]` |
| 部分reset/自动timeout | 对应深度历史填充新帧；未reset环境保留历史；已返回观测不被修改；安装扰动只作用于reset环境 |
| 配置回归 | 排除新增depth组/相机配置及新任务num_envs后，train/play环境配置等价；原PPO/Critic配置完全相同 |
| 原任务回归 | 原model_29999.pt严格加载，actor135/critic777，10步有限奖励 |
| 原生算法 | 实例类型为PPO/MLPModel，Actor无GRU/速度估计器，TensorBoard无辅助速度loss |
| Critic隔离 | 修改深度不改变Critic输出 |
| checkpoint | 新runner保存/加载通过；旧无视觉、旧PBFM架构模型通过原生strict加载报错，不自动转换 |
| 导出 | 原生TorchScript误差0；ONNX checker通过，ReferenceEvaluator误差1.86e-8 |
| 实际Train入口 | train.py CPU4环境、2轮完成；保存配置、checkpoint、TensorBoard |
| 实际Play入口 | GPU训练模型在CPU加载；默认导出/元数据成功；Viser HTTP200、20步推理/同步及reset通过 |
| GPU Viser | 16环境，11步及reset通过 |

源码相机和预处理从已验证代码原样搬迁。新的环境子类已重测history/reset；没有重新进行完整碰撞物理基准或长训。

### PPO更新结果

| 运行 | 轮数 / 总控制步 | 耗时 / SPS | 首层CNN梯度范围（裁剪前） | Torch峰值 |
| --- | --- | --- | --- | --- |
| CPU4环境 | 2 / 192 | 3.01s / 63.82 | .03607–.43658 | 未统计CPU峰值 |
| GPU16环境 | 2 / 768 | 2.48s / 309.42 | .04277–.85893 | 212,675,584字节，约202.82MiB |

每次40个minibatch反向；CNN、Actor MLP、Critic参数都更新，loss和观测/奖励均有限。GPU各轮value loss `.02606 → .00661`、surrogate `.30728 → .32248`，没有辅助loss。耗时包括采集、学习及保存，不含环境初始化；GPU仍有其他训练并发，非独占性能基准。Torch显存统计不含Warp、CUDA上下文和其他进程。

GPU模型重载到CPU的动作误差`5.14e-7`。同一观测仅修改深度时，动作最大变化：全零`.00414`、全255`.01624`、跨环境打乱`.00285`、历史倒序`.00088`。说明视觉确实进入策略且参与梯度更新，不能证明视觉学习已带来收益。

## 使用命令

在项目根目录执行，新任务自动启用相机。旧独立相机的 `--enable-depth-camera` / `--depth-camera.*` 参数已移除。

```bash
# GPU短训；确认资源后再增加迭代数
uv run python scripts/train.py Unitree-Go2-Stairs-Depth \
  --env.scene.num-envs 16 --agent.max-iterations 2 --agent.run-name stairs_depth

# CPU真实入口验证（已运行）
uv run python scripts/train.py Unitree-Go2-Stairs-Depth \
  --gpu-ids None --env.scene.num-envs 4 --agent.max-iterations 2 \
  --agent.run-name stairs_depth_cli

# 本次生成的新模型，仅用于流程验证，尚不具备经过验证的爬阶能力
uv run python scripts/play.py Unitree-Go2-Stairs-Depth \
  --checkpoint-file logs/rsl_rl/go2_stairs_depth/verify_20261116_193816_311003/model_1.pt \
  --num-envs 1 --viewer viser --no-export

uv run tensorboard --logdir logs/rsl_rl/go2_stairs_depth
```

需要导出时移除`--no-export`。导出接口已改为原生CNNModel接口：

- TorchScript：`policy(obs_1d, [depth_image])`，obs为float32 `[1,135]`。
- ONNX：输入名`obs`与`depth_image`，分别为 `[1,135]`、`[1,8,18,32]`。
- 导出的深度输入是**float32 [0,1]**，在外部将uint8除255。环境训练时仍可传uint8，由共享CNN内部转换。
- 历史顺序为旧到新，导出模型不维护相机缓存。原生模型内部包含本体观测归一化。
- Play导出目录包含`depth_contract.json`，保存输入说明和相机配置。同run再次导出覆盖其exported文件。
- checkpoint不自动重建环境相机配置；修改任务相机参数后，Play必须使用一致配置。本次固定默认配置，未另造Runner契约系统。

### 证据目录

- CPU：`logs/rsl_rl/go2_stairs_depth/verify_20261116_193713_156527/validation.json`，含模型、TensorBoard、导出。
- GPU/Play：`logs/rsl_rl/go2_stairs_depth/verify_20261116_193816_311003/validation.json`，含模型、TensorBoard和Play导出。
- Train入口：`logs/rsl_rl/go2_stairs_depth/2026-11-16_19-37-24_stairs_depth_cli/`，含params与checkpoint。
- GPU目录的`additional_evidence.json`保存自动timeout/安装扰动、旧模型拒载、源码CNN对照及实际Play入口结果。

沙箱测试设置了`UV_CACHE_DIR=/tmp/dog-mjlab-uv-cache`、`MPLCONFIGDIR=/tmp/dog-mjlab-mpl`、`XDG_CACHE_HOME=/tmp/dog-mjlab-cache`以使用可写缓存；普通终端不需要这些变量。

## 结论边界

- **移植接入成功、训练运行成功**：已验证共享CNN、原生PPO、保存加载与Play服务端链路。
- **视觉学习有效、跨阶任务训练成功**：尚未证明，需长期训练及正常/遮挡/打乱深度对照。
- Viser只验证服务端UI、HTTP和状态同步，未人工检查浏览器画面或真实手柄；未增加专用深度图网页面板。
- 仅验证CPU和单GPU；未验证多GPU、实机、ONNX Runtime/TensorRT或动态batch导出。
- 依赖固定版本，P-BFM安装随机化仍访问MJLab RayCastSensor内部buffer；未来升级需要重新核验。
- 以前`go2_stairs_pbfm_depth`的GRU/大残差模型及测试记录仅为历史资产，不能用于当前任务或作为当前结构性能证据。

## 按上游原文件名整理感知模块（2026-11-16）

按用户要求，`src/perception/` 直接保留 P-BFM 的 `depth_camera.py` 与 `instinct_direct_depth.py`，不再设 `pbfm/` 或 `depth_runtime/` 子目录。两文件从固定提交 `2aa985ac50162e446532d1e7231f81902c221e49` 读取，保留完整源文件；增加来源/许可注释，将深度模块导入改为本地相对导入。AST 对照通过，未改上游算法实现。

Go2 安装参数移入 `src/tasks/velocity/config/go2/stairs_depth.py::go2_depth_config`；保留此前 float32 旋转转四元数的计算精度，避免目录整理引入外参数值变化。`depth_observation.py` 使用 P-BFM 原生 `make_depth_camera_sensor_cfg` 工厂，仅负责环境生命周期、历史重置及观测输出。保留 `pb_depth` 配置字段及现有网络参数键。

移除早期独立相机的自定义实现、`depth_processing.py`、`depth_history.py` 和 `DepthCameraEnv`，以及 Train/Play 的 `--enable-depth-camera` / `--depth-camera.*` 参数。视觉任务自动启用深度；原无视觉任务仍使用原生 MJLab 环境。此项有意移除了旧独立相机 CLI/Python 接口，未改动无视觉任务或视觉任务的训练语义。README、深度使用说明和早期报告已同步标注。

本次实际检查：

| 检查 | 结果 |
| --- | --- |
| 整理前后对照 | CPU各2环境，seed42；无视觉/视觉任务reset、4步零动作、所有观测、reward、done/timeout、qpos完全一致；视觉部分reset输出完全一致，已返回样本未被改写；相机及RL配置一致 |
| 正式Train入口 | CPU2环境、2次PPO更新、96控制步完成，约40 SPS；保存model_0/model_1及配置和TensorBoard |
| 参数与日志 | model_0→model_1的CNN、Actor、Critic参数均更新且有限；TensorBoard两次value loss为0.0422084、0.00770336，surrogate为0.231318、0.254627，entropy有限 |
| 整理前视觉checkpoint | 通过实际Play加载/导出路径strict加载，10步动作及奖励有限，TorchScript导出、ONNX checker和元数据通过 |
| 原无视觉checkpoint | 原model_29999.pt通过实际Play的strict加载，10步动作及奖励有限 |
| 源码及静态检查 | 两个原名模块与固定提交的AST一致（仅适配import）；语法检查与git diff --check通过 |

Play检查将交互Viewer替换为有限步数的无窗口循环，只验证实际加载、导出和策略执行路径；未重测Viser服务端/浏览器、实体手柄或GPU。本次仅为结构整理回归与短时训练检查，未证明视觉收益或爬阶训练收敛。

实际训练命令（当前已安装依赖）：

```bash
OMP_NUM_THREADS=2 uv run --no-sync python scripts/train.py Unitree-Go2-Stairs-Depth \
  --gpu-ids None --env.scene.num-envs 2 --agent.max-iterations 2 \
  --agent.run-name perception_source_layout
```

普通`uv run --locked`尝试重建本地editable包时，沙箱无法联网获取构建依赖`setuptools>=77`，因此本次使用`--no-sync`复用现有环境；未升级依赖或改动锁文件。这不等于验证了重新安装流程。

训练产物保留于 `logs/rsl_rl/go2_stairs_depth/2026-11-16_20-03-38_perception_source_layout/`。前后对照、Play日志与导出副本位于 `/tmp/dog-perception-layout-MXMn4b/`，不是项目运行依赖；未向仓库新增测试脚本。既有模型、导出文件和日志未覆盖。


## 第三视角扫描可视化（2026-11-16）

新增正式运行模块 `src/playback/depth_scan.py`，由 `scripts/play.py --show-depth-rays` 启用。使用Viser既有调试绘制接口叠加完整视野、Actor裁剪区域、抽样射线及命中点；支持显示开关、暂停、reset和当前环境选择。感知仍计算全部像素，抽样仅影响显示。读取安装随机化后的实际世界射线，避免名义外参重建造成调试起点偏差；没有修改P-BFM原文件、相机安装/预处理、奖励或PPO。

CPU2环境验证：连续3步及部分reset后，世界射线计算的交点与sensor实际hit_pos_w一致（容差1e-5），两环境叠加坐标有限；绘制前后qpos、图像观测和Torch RNG保持一致。Viser实际服务在127.0.0.1:8096完成setup、叠加开关、3步策略执行、reset及场景同步，HTTP200，测试后关闭。Play帮助显示新参数；git diff --check通过。未进行浏览器人工观感、实体手柄或GPU性能验证；不是训练效果评估。

临时验证代码和输出在 `/tmp/check_depth_scan_viewer.py`、`/tmp/check_depth_scan_viewer.log`、`/tmp/check_depth_scan_server.log`，未向项目加入测试脚本。实际使用命令和颜色说明见[深度观测说明](../depth_camera.md#第三视角检查扫描范围)。
