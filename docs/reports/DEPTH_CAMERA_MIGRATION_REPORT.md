# MJLab 1.4 深度相机接入报告

## 结论和范围

本报告记录早期可选独立相机阶段；后续视觉任务实现及验证见 [P-BFM视觉移植报告](PBFM_DEPTH_REPRODUCTION_REPORT.md)。末尾限制描述的是当时的实现范围。后续已按要求移除本报告中的独立相机分支及旧 CLI/Python 接口；当前只保留 P-BFM 原名模块与视觉任务连接，使用方法见 [深度观测说明](../depth_camera.md)。以下旧接口和测试记录仅作历史存档。

已实现默认关闭、独立于 PPO 观测的 Go2 深度相机，使用 MJLab 1.4.0 原生 RayCastSensor。CPU 几何/生命周期/原策略回归及 GPU 1、16、128、256 环境测试通过。原 checkpoint 的完整加载、相机关闭/开启各2次 PPO 更新、保存/重载、TensorBoard 和 Viser 服务端流程通过。未做长时收敛、浏览器人工观感或实体手柄验收。

开始时 Git 工作区干净，基线提交 `a45df50`。没有修改上游源码、机器人资源、奖励、终止、课程、域随机化、执行器、PPO网络或算法；没有删除或改写任何现有训练日志、checkpoint、数据集。测试图像、日志、短训练模型均放在 `/tmp/dog-depth-*`。按此前明确请求删除了两个旧测试文件，没有向仓库加入新的临时测试脚本。

## 版本与来源

| 组件 | 修改前 | 修改后 |
| --- | --- | --- |
| Python | 3.11.14 | 不变 |
| MJLab | 1.4.0 | 不变 |
| MuJoCo / MuJoCo-Warp | 3.8.1 / 3.8.1 | 不变 |
| Warp | 1.12.0 | 不变 |
| PyTorch | 2.7.1+cu128 | 不变 |
| RSL-RL | 5.2.0 | 不变 |
| Viser | 1.1.1 | 不变 |

实际 MJLab 导入路径：`/home/xhr/Dog_mjlab/.venv/lib/python3.11/site-packages/mjlab/__init__.py`，非 editable 上游。uv.lock 未改动；`uv pip check` 检查143个已安装包通过，`uv lock --check --offline` 解析144个锁定包通过。无依赖冲突、安装或升级。

参考 P-BFM 的准确提交为 `2aa985ac50162e446532d1e7231f81902c221e49`，分析了要求中的7个文件及安装的 MJLab 1.4 Sensor/Scene/Env 源码。其许可是 CC BY-NC 4.0；三个改编模块保留来源、修改说明和许可证副本。`pyproject.toml` 仅修改许可元数据，声明 `Apache-2.0 AND CC-BY-NC-4.0` 并打包许可证，依赖配置没有变化。

## 文件变更

| 文件 | 作用与原因 |
| --- | --- |
| DEPTH_CAMERA_MIGRATION_PLAN.md | 实现前记录基线、源码结论、安装、生命周期、验证方案 |
| src/perception/__init__.py | 导出配置和环境工厂 |
| src/perception/depth_camera.py | 参数校验、完整内参射线模板、原生Sensor配置、独立读出、实际世界姿态 |
| src/perception/depth_processing.py | float32归一化、有效加权降采样、可选裁剪/噪声/失效/尺度 |
| src/perception/depth_history.py | 可选独立环形历史、延迟采样及部分reset填充 |
| src/perception/environment.py | 关闭时返回原生环境；开启时只追加sensor及最终sense后的读出 |
| scripts/train.py | 开关和相机配置；保存实际场景及开启时的相机配置 |
| scripts/play.py | 同样的开关和配置，沿用原策略和Viewer |
| docs/depth_camera.md | 接口、坐标、生命周期、Train/Play 使用命令及视觉任务入口 |
| docs/third_party/P-BFM-LICENSE.txt | P-BFM完整许可副本 |
| pyproject.toml、README.md | 许可声明、使用文档入口 |
| tests/test_joint_delay.py、tests/test_terrain_progress.py | 按此前明确删除指令移除，与相机功能无关 |
| docs/terrain_curriculum.md、MJLAB_1_4_MIGRATION_REPORT.md | 标明旧测试结果为历史记录，移除失效的复查指令 |

## 接口与行为

相机绑定 `robot/base_link`，平移 `(0.34,0,0.04)m`，下俯25°。Body为前/左/上，光学轴为右/下/前，四元数wxyz。图像64×36、水平89°/垂直58°，Z范围0.1–2.5m，每策略步更新。默认组0筛选，避开Go2 visual组2和collision组3，不改变实际碰撞过滤。安装固定；历史、裁剪、降采样、噪声和尺度变化默认关闭。

| 原生/参考接口 | 本项目适配 |
| --- | --- |
| RayCastSensorCfg + ObjRef | 原生Sensor绑定base_link；自定义pattern只生成像素中心射线 |
| 原生PinholeCameraPatternCfg | 不使用其单fovy/-Z/边缘采样假设；独立fx/fy与光学+Z |
| sensor.data.distances | 保留原始米制距离，同时乘光学单位射线z得到Z-depth |
| include_geom_groups / exclude_parent_body | 默认组0及排除父体；过滤机器人所有组而非只依靠父体排除 |
| Sensor.update(dt) | 仅失效缓存；真正求交仍由官方sim.sense()执行 |
| ManagerBasedRlEnv.reset/step | 调用super后读出；不插入额外物理步、不改变奖励/终止更新时序 |
| _reset_idx(env_ids) | 保留已有reset IDs，最终sense后只填满这些环境历史，无额外nonzero同步 |
| P-BFM DirectDepthRuntime | 浮点、通用容量、固定可配置延迟，默认关闭；不继承其网络输入格式 |
| RSL-RL TensorDict | 内容与维度不变，深度放在env.depth_camera下 |

`depth_raw`、`depth_meters`、`depth_valid_mask` 为 `[N,36,64]`；归一化默认同形状、单帧 `[N,1,36,64]`、可选历史 `[N,T,36,64]`。无效Z统一2.5m/归一化1，并输出mask。raw保留原生-1未命中哨兵。开启预处理时仅归一化/历史分辨率变化，米制测量保持原生分辨率。

历史从旧到新，capacity=`delay+(T-1)*skip+1`；reset填满对应环境所有槽位，既不读取未初始化值，也不跨episode。初始化额外forward/sense用于读出默认状态，不额外reset；相机关闭时没有sensor、图像或历史分配。默认相机不消耗训练RNG，可选噪声使用独立Generator。

## 实际测试结果

### 几何、图像和数据

- CPU Flat/Stairs/Rough各1环境完成初始化/reset/step和PNG保存。输出均为float32 `[1,36,64]`，有限。有效像素比例分别约80.56%、100%、100%。随机Rough任务可能分到平面/坡面，因此另将调试机器人放到现有 `random_rough` 第7难度行、第5列的高度场，获取不规则地形图像，有效比例77.78%；没有修改地形实现或任务预设。
- 在仅用于验证的场景添加正前/左侧Box、右侧Mesh及被过滤的组3Box。前障碍中心像素 `(row=17.414,col=31.5)`，左侧 `(17.380,13.042)`，右Mesh `(17.459,45.784)`；分别命中58、71、37像素。地面出现在图像底部；旋转一个环境的机器人后只有该环境图像变化。
- 逐像素用独立CPU `mujoco.mj_ray` 查询作参考，命中mask完全一致，沿射线最大误差 `4.76837158203125e-7m`。验证场景组0/2/3分别4/33/24个geom，其余组为空。
- 3环境不同高度产生不同深度；显式部分reset保留其他环境历史；自动timeout reset用新帧填满对应历史。
- 合成序列验证T=3、skip=2、delay=1的时间顺序、只重置一条环境；NaN/Inf与有效加权降采样、全像素dropout、无效配置拒绝通过。
- 可选裁剪/降采样后的内参主点、Gaussian+尺度+dropout批处理、有限性和[0,1]范围通过；重置相机Generator后输出可复现，处理前后全局Torch RNG状态完全一致。
- GPU16环境启用T=3/skip=2/delay=1，部分reset `[0,3,7]`、自动timeout reset、环境隔离通过；额外30步后Torch allocated变化 `-8192 bytes`，未见持续显存增长，输出有限。该短检查不是长期泄漏证明。

### 原行为和训练

| 任务 | Actor | Critic | Action |
| --- | ---: | ---: | ---: |
| Flat | 47 | 74 | 12 |
| Rough | 234 | 261 | 12 |
| Stairs | 135 | 777 | 12 |

物理步长0.005s、decimation4、控制步长0.02s不变。Stairs、CPU3环境、相同seed=123和6步相同动作，关闭/开启相机的Actor、Critic、reward、qpos最大绝对差均为0，done一致。任务/机器人/奖励/终止/课程/随机化/PPO配置文件没有任何改动。

CPU16环境，读取现有 `logs/rsl_rl/go2_stairs/2026-11-15_22-46-30_stairs_adaptive/model_29999.pt`：

- 关闭/开启相机均通过Actor、Critic和优化器等完整checkpoint加载，也通过与Play一致的严格Actor加载。
- 各执行10步旧策略，再各执行2次有效PPO更新。Actor/Critic参数均改变，loss和reward有限。两模式得到相同loss：value `[0.00035755065,0.00019463624]`，surrogate `[-0.03635546,-0.04413313]`，entropy `[6.08095353,6.07979956]`。
- 新模型保存到 `/tmp/dog-depth-ppo-v2-False`、`...-True`；用新建runner完整重载通过。TensorBoard读回Loss/value、Loss/surrogate、Loss/entropy、学习率、Policy/mean_std、Perf及任务Metrics标签。
- 另直接调用真实 `scripts/train.py` 的run_train完成相机开启的1次更新，确认 `params/env.yaml`、`params/depth_camera.yaml` 和 `model_0.pt` 正常生成，输出在 `/tmp/dog-depth-train-entry`。CLI单独验证任务、开关、历史和环境数解析。
- Train沿用MJLab `TYRO_FLAGS`，布尔值需写成 `--enable-depth-camera True` / `--depth-camera.enable-history True`；Play使用不带值的开关。已按真实解析结果修正文档，没有改变原有CLI规则。

这些是短期兼容性检查，不是训练收敛或长期策略性能比较。

### Play / Viser

关闭/开启相机分别创建原生ViserPlayViewer，加载旧Actor，监听本机 `127.0.0.1:8097`，HTTP返回200；通过Viewer自身 `_execute_step()` 的10步策略执行、场景同步及Viewer reset，测试结束关闭服务。没有浏览器客户端或实体手柄输入，因此不声称完成浏览器交互/实际手柄验收。未给Viser添加深度图面板，验证期间曾使用独立调试工具保存PNG；该工具现已按要求删除。

验证脚本最初遇到两类测试条件问题：本机HTTP误走代理返回502，改为绕过代理；测试脚本将inference_mode创建的上游张量在模式外重置/重载而报错，改用原生Viewer的no_grad步进及新建runner重载。相机关闭时同样存在该测试条件限制，没有修改上游来绕过它。

## GPU扩容与性能

RTX4070 Laptop 8GiB，驱动570.195.03/CUDA12.8，Warp报告Toolkit12.9。已有用户训练PID103181占用约4284MiB，保留运行。所有GPU测试逐个进程执行；最高256环境测量结束时设备总占用6611MiB、剩余1205MiB，未继续扩大规模，无CUDA OOM。

下表为扩容验证时的实测数据；1环境为Flat、其余Stairs，预热5/10步、测量20/50步。SPS统计全部环境步数，sense包含现有其他传感器，Torch内存不包含Warp/BVH和CUDA上下文。

| N | SPS | 全部sense ms/步 | 深度处理 ms/步 | Torch allocated MiB | Torch reserved MiB | 有限性 |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 44.29 | 0.515 | 0.224 | 8.42 | 24 | 通过 |
| 16 | 732.60 | 1.254 | 0.300 | 10.31 | 28 | 通过 |
| 128 | 4980.66 | 2.997 | 0.177 | 25.26 | 48 | 通过 |
| 256 | 8156.80 | 5.822 | 0.260 | 40.54 | 94 | 通过 |

最终代码四模式测试：Stairs Play、N=16、预热20步、测量100步，历史为T8/skip5/delay1；PNG每步保存env0。所有输出有限。

| 模式 | SPS含I/O | 全部sense ms/步 | 深度处理 ms/步 | 相机持久缓存bytes | Torch allocated MiB | GPU总占用MiB（结束） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 关闭 | 829.59 | 0.958 | 0 | 0 | 8.47 | 5590 |
| 开启 | 880.18 | 1.221 | 0.156 | 543808 | 10.31 | 5687 |
| 开启+每步PNG | 739.39 | 1.375 | 0.301 | 543808 | 10.31 | 5623 |
| 开启+历史 | 714.30 | 1.437 | 0.218 | 5999744 | 15.51 | 5547 |

PNG累计I/O为0.03605s，扣除此项后的SPS约751.92，仍包含GPU同步及诊断开销。Torch reserved分别24/28/28/28MiB。设备利用率采样均约100%，包含用户训练，不能视为本相机独占利用率。开相机一组SPS反而高于关闭组，说明并发GPU负载/时序扰动显著，**不能据此声称相机加速，也不能将这些数值作为独占GPU开销比例**；空闲GPU应按相同命令重测。

## 复现与交付状态

当前视觉任务 Train/Play 命令在 [docs/depth_camera.md](../depth_camera.md)；本报告记录的可选独立相机接口已移除。独立调试脚本已按要求删除；上述图像和性能测试为历史记录，训练资产与验证结果保留。环境检查：

```bash
uv run python -c "import mjlab, importlib.metadata as m; print(m.version('mjlab'), mjlab.__file__)"
uv pip check
uv lock --check --offline
```

本次临时验证还执行了 `/tmp/dog_depth_validate.py`（几何/历史/同seed回归）、`/tmp/dog_depth_rl_validate.py`（PPO/加载/日志）、`/tmp/dog_depth_viser_validate.py`、`/tmp/dog_depth_gpu_reset.py`、`/tmp/dog_depth_perf.py`。它们是本机临时证据，不作为项目运行依赖，系统清理/tmp后不保证保留。关键结果已写入本报告；未把中间文件重新加入仓库。语法编译、`git diff --check`、依赖检查通过。

当前限制：没有安装误差随机化、RGB、深度Viser面板或视觉策略；GPU长期稳定性、空闲设备性能和浏览器/实体手柄仍需对应条件下验证。固定安装和默认筛选组已按现有Go2/地形核验，未来更换机器人/障碍物组时必须重新检查。未来CNN+PPO需单独设计输入合约、rollout缓存和终止帧处理，并明确新旧checkpoint兼容性；本次不改变它们。
