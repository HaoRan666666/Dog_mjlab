# MJLab 1.4.0 迁移报告

测试精简记录：按用户要求删除了单独检查内部融合组数量、缓冲对象身份及set_lags别名的用例，以及零延迟用例中的内部组数量断言；保留实际控制输出、延迟周期、部分reset、零延迟、机器人参数和课程边界验证。清理了多余配置复制及未使用的地形测试夹具字段。当前共11项测试，执行 `uv run --no-sync python -m unittest discover -s tests -v` 全部通过。下文12项/15项计数为此前执行时的历史结果。

## 后续变更：采用1.4原生执行器

用户在了解独立/共享延迟差异后要求采用新版原生机制。`common.py` 通过 `dataclasses.replace` 给原有 `BuiltinPositionActuatorCfg` 设置内联延迟，删除 `actuator_compat.py`。同一环境内髋、大腿、小腿共12关节共享延迟缓冲；各环境有各自的延迟值。延迟范围0/1/2物理步（0/5/10 ms）、更新周期4子步、hold_prob=0、per_env_phase=False、PD增益、力矩限制及控制频率保持原值。此变更不再保留旧版三组独立采样语义。

原有延迟测试改为调用官方 `BuiltinActuatorGroup.apply_controls`，检查实际融合后的控制输出、各关节索引、部分reset、共享延迟与各环境不同值、更新周期和零延迟。没有新增项目测试文件。

本次验证：12项现有单元测试全部通过；Flat/Rough/Stairs的训练和Play配置均确认使用原生位置执行器和原延迟参数。Stairs训练/Play各16个CPU环境，实际确认零custom执行器、一个融合延迟组，严格加载旧 `2026-11-15_22-46-30_stairs_adaptive/model_29999.pt` 的Actor并各运行20步；动作、观测、奖励、qpos/qvel/qacc均有限，输入输出维度保持135/777/12。训练配置继续完成2次真实PPO更新，Actor/Critic均更新且参数有限，value loss为0.0557434、0.0924445，surrogate loss为0.102361、-0.0492015。Critic为新初始化，此检查不是完整续训或收敛验证；未改写checkpoint、未运行GPU/Viser/实体手柄检查。

复查命令：`uv run --no-sync python -m unittest discover -s tests -v`；短训练使用 `uv run python scripts/train.py Unitree-Go2-Stairs --gpu-ids None --env.scene.num-envs 16 --agent.max-iterations 2 --agent.run-name native_actuator_check`。下次启动Train/Play即使用原生共享延迟，现有进程不会热切换。

## 此前变更：采用1.4默认地形机制

用户明确要求完全采用MJLab 1.4默认地形机制。已删除 `src/terrains/mjlab_compat.py`，Train/Play直接传入任务配置，不再展开旧地形列或覆盖初始环境分配。Stairs训练为20×3、Rough为10×7，Play保持随机5×5，Flat保持平面。Stairs的1024个环境按15%/65%/20%分配为154/665/205。原地形类型、台阶高度、难度行数、课程升降级、奖励、观测、控制和执行器延迟配置保留。

默认 `.venv` 已在后续同步为MJLab 1.4.0。以下初次迁移结果按历史状态保留；其中保留旧地图的几何一致性和训练/Play验证结果不等于已验证当前默认地图。

本次变更验证（默认 `.venv`、CPU）：

- 现有12项单元测试通过。课程测试的模拟列索引由3改为1，对应当前三列中的倒金字塔楼梯；升降级断言保持原样。
- 直接构建官方TerrainEntity，验证Flat训练/Play均为平面，Rough训练10×7、Stairs训练20×3，两者Play均5×5。Stairs的1024环境实际分配154/665/205，初始等级全部为0。
- Stairs训练/Play配置分别构建16个真实环境并reset，严格加载 `2026-11-15_22-46-30_stairs_adaptive/model_29999.pt` 的Actor，各执行20个策略控制步；动作、观测、奖励、qpos/qvel/qacc均有限。Actor/Critic观测维度135/777、动作12保持不变。
- 在上述训练环境继续执行2次真实PPO更新，Actor/Critic参数均更新且有限；value loss为0.0662641、0.0979462，surrogate loss为0.155157、-0.0459357。仅加载旧Actor，Critic为新初始化；这不是完整checkpoint续训或收敛验证。检查期间未写回旧checkpoint，也未新增项目测试文件。
- 本次未运行GPU仿真、Viser浏览器或实体手柄检查；CPU后端初始化时提示无可见CUDA设备，CPU检查正常完成。地形的1024环境分配检查不代表1024环境GPU仿真验收。

可用现有入口复查：`uv run --no-sync python -m unittest discover -s tests -v`；短训练使用 `uv run python scripts/train.py Unitree-Go2-Stairs --gpu-ids None --env.scene.num-envs 16 --agent.max-iterations 2 --agent.run-name terrain14_check`。下次启动Train/Play即采用新地图；已启动的进程保持启动时的地图。

## 初次迁移结论与当时状态

**已完成独立环境中的 MJLab 1.4.0 依赖迁移、必要代码适配及 CPU 训练/Play 验证；尚未完成默认 `.venv` 切换和 GPU 验收。**

- 已验证环境：`/home/xhr/Dog_mjlab/.venv-mjlab-1.4`。
- `import mjlab` 实际路径：`.venv-mjlab-1.4/lib/python3.11/site-packages/mjlab/__init__.py`，发行版本 **1.4.0**。
- 原 `.venv` 仍是 MJLab 1.2.0。PID **22799** 从 2026-11-15 开始运行原 Stairs 训练，仍引用该环境；没有中止、迁移或覆盖它。
- 宿主机为 NVIDIA GeForce RTX 4070 Laptop GPU，8188 MiB，驱动 570.195.03 / CUDA 12.8。最后一次查询可用显存 **306 MiB**，不足以安全另开 CUDA 仿真，因此未启动 16/128/512 GPU 扩容测试。
- 原 Git 分支 `main`、基线提交 `51a5bdecbdd2e675f8987d44851bb5765521663a`；开始时工作区干净。没有 reset、提交、改写历史或改动上游库；旧日志、checkpoint、MJCF、OBJ 均保留。

当前执行项目命令前先设置：

```bash
export UV_PROJECT_ENVIRONMENT=.venv-mjlab-1.4
uv sync --locked
uv run python -c "import mjlab; import importlib.metadata as m; print(m.version('mjlab'), mjlab.__file__)"
uv pip show --python .venv-mjlab-1.4/bin/python mjlab
uv pip check --python .venv-mjlab-1.4/bin/python
uv tree --locked
```

**旧训练结束前不要对默认 `.venv` 执行同步。** 本报告不把 CPU 检查称为 CUDA 验收，也不把短期 PPO 更新称为训练收敛。

## 官方来源与版本

核对的是官方 [v1.4.0](https://github.com/mujocolab/mjlab/tree/4360096b49c1bcc478668c11ce7d458db747e49d)，不是 main：

- [1.4.0 Release Notes](https://github.com/mujocolab/mjlab/releases/tag/v1.4.0)
- [跨版本涉及的 1.3.0 Release Notes](https://github.com/mujocolab/mjlab/releases/tag/v1.3.0)
- tag 中的 `pyproject.toml`、`docs/source/changelog.rst` 和 `src/mjlab` 相关模块。
- [PyPI 1.4.0 元数据](https://pypi.org/pypi/mjlab/1.4.0/json)。本地下载的发布 JSON/tag 元数据已按用户要求清理，官方链接和提交标识保留在本报告中。

安装 wheel 的全部 `.py` 文件与 tag 源码字节一致。wheel SHA256：
`fe0ba580857d85bfcdb8cf89c9ec71e3c29c89c744de1bb524e7276eb5cff4bc`。

| 依赖 | 升级前 `.venv` | 已验证的新环境 |
| --- | --- | --- |
| Python | 3.11.14 | 3.11.14 |
| uv | 0.9.5 | 0.9.5 |
| MJLab | 1.2.0 | **1.4.0** |
| MuJoCo | 3.5.0 | 3.8.1 |
| MuJoCo-Warp | 3.5.0 | 3.8.1 |
| Warp | 1.12.0 | 1.12.0 |
| PyTorch | 2.7.1+cu128 | 2.7.1+cu128 |
| RSL-RL | 5.0.1 | 5.2.0 |
| Viser | 1.1.1 | 1.1.1 |
| mjviser | 未安装 | 0.0.14 |

官方要求 `mujoco~=3.8.0`、`mujoco-warp>=3.8.0.3,~=3.8.0`、`rsl-rl-lib==5.2.0`；旧 MuJoCo/Warp 固定 3.5.0 与之冲突，按官方范围升级。Torch `>=2.7.0`、Warp `>=1.12.0` 已满足，保留原固定版本和 cu128 索引。

首次解析的 mjviser 0.0.17 引入 `mujoco-core==4.0.1`，与本次固定 3.8 的运行目标不符；改为官方要求的 mjviser 0.0.14，最终 lock 不含 mujoco-core。仅上述四个旧包升级，新增 mjviser，其余已锁依赖版本未变。不存在 editable MJLab、双重 MJLab 源或上游开发用 nightly/git 覆盖。`uv lock --check --offline`、`uv sync --locked --offline` 和 `uv pip check` 均通过。

## 接口审计和适配

| 模块 | 源码比较结论及处理 |
| --- | --- |
| ManagerBasedRlEnv | reset 仍返回 `(obs, extras)`，step 仍返回 `(obs, reward, terminated, truncated, extras)`；auto_reset 新字段默认 True，保留自动批量 reset。物理子步→终止/奖励/指标→reset→command/event→forward/sense→观测的主要次序保持。reset 新增 `command_manager.compute(dt=0)`，保留上游修复并记录差异。 |
| Observation Manager | 项目 term 顺序、noise、scale、history 配置均保持；历史仍按各 term 自身历史排列后拼接，无网络输入重排。上游改动主要是 NoiseModel 分组/reset 和空组处理。 |
| Reward/Termination/Metrics | 新增 `(num_envs,)` 输出校验，项目实际运行通过；新 per_substep/recorder 功能保持默认未启用。所有奖励、终止和指标函数及原参数保持。 |
| Event Manager | reset 要求具体 env_ids，环境已提供；域随机化与课程参数保持。初次迁移增加的 terrain 列分配 startup term 已随兼容层移除；当前使用官方初始化。 |
| Scene/Entity | 保留 EntityCfg + EntityArticulationInfoCfg；本项目原本未用 ArticulationCfg。1.4 内部按 spec 构建 Simulation，项目继续使用 ManagerBasedRlEnv 入口，无直接依赖旧构造参数。关节顺序、初始状态及编译后的质量/惯量/增益/碰撞数组回归通过。 |
| 模型资源 | `mjlab.utils.os.update_assets` 已移除，改用官方同类机器人使用的 `MjSpec.from_file` 原生相对路径解析。XML/OBJ 未改。 |
| Actuator | 当前直接使用 `BuiltinPositionActuatorCfg` 内联延迟，采用官方融合路径。用户明确接受同一环境三组共享采样，初次迁移的独立分组适配已删除。 |
| Actuator 默认值 | 新版 frictionloss 默认 None，显式写回旧值 0.0；armature 原本显式指定，保持。未改 PD 控制律、刚度、阻尼、effort limit。 |
| 地形 | 按用户后续选择，直接使用1.4 curriculum 一类型一列并按权重分配机器人的机制。旧列展开及startup分配恢复已移除；Play也直接使用官方随机生成和分配流程。 |
| 碰撞缓冲 | Rough 原固定 nconmax=35 在 Play 初始化触发 `nconmax must be >= 36`；改为 None 自动估算。Flat/Stairs 原已为 None。只改存储容量，无碰撞过滤或 solver 调参。 |
| RSL-RL Wrapper | 源码接口保持 TensorDict、float reward、long done、`extras['time_outs']`；原 action clip 配置保持。12 维动作，actor/critic 网络及 PPO 超参数不变。 |
| Runner/checkpoint | 5.2 仍支持现有 actor/critic/optimizer state 字典和 strict load；实际旧 checkpoint 加载及续训通过。Train 显式传 `map_location=device`，支持 GPU checkpoint 在当前 CPU 验证环境恢复。该跨设备缺陷在旧入口也存在。 |
| Viser | ViserPlayViewer(env, policy) 接口保持；内部由 mjviser 提供场景。地形预览的旧 conversions 改为 mjviser，并按 geom 世界变换合并网格。预览菜单保留旧 16 项，没有加入上游新增菜单项。 |

初次迁移的配置回归核对范围包括 train/play 的奖励、终止、课程、随机化、观测顺序与历史、action scale、episode、command、viewer 和机器人实体。只允许明确的延迟配置表示转换、移除的 multiccd 字段和 Rough 接触容量差异；新增上游默认字段单独审计。

## 保留的行为与上游不可完全等价部分

- 物理步长 **0.005 s**，decimation **4**，控制周期 **0.02 s / 50 Hz**；action scale **0.25**。
- hip/thigh PD 为 **20/1**，calf 为 **40/2**；对应 armature **0.01/0.01/0.02**，effort limit **23.5/23.5/45**。
- 延迟在 **0/1/2 个物理步**均匀采样，每4子步更新一次。初次迁移曾保留三个独立组；当前按用户要求使用官方融合路径，每环境12个关节共享延迟，各环境分别采样。部分reset清除相应环境历史，首个目标填充历史，零延迟直通。
- Flat、Rough、Stairs 动作均 **12**。Actor/Critic 维度分别 **47/74、234/261、135/777**；Stairs 各 term 使用原 3 帧历史。
- 初次兼容方案曾保留 Rough **10×20**、Stairs **20×20**（楼梯列数3/13/4），并通过固定种子42的几何及初始位置比较。后续已改用默认机制，当前为Rough **10×7**、Stairs **20×3**，不能再宣称当前训练地图与1.2相同。
- 保留原机器人碰撞 group/contype/conaffinity/condim/friction/solimp 等数组。现有 Go2 没有轮子；机器人 Mesh 是可视几何，实际接触含 sphere、box、cylinder，地形含 box/heightfield。Mesh 碰撞用独立测试夹具验证，未给机器人添加 Mesh 碰撞。
- **MuJoCo 3.8 的 MULTICCD 恒启用**，旧版 `multiccd=False` 无法原样表达。不能承诺逐步动力学数值一致；专项测试确认接触静态高度有毫米级差异。
- `reset()` 的 command compute 和 extras log 清理时机为官方修复，会影响首帧派生指令和日志内容；没有逆向修改上游来保留缺陷。
- ContactSensor 的全局坐标修复只作用 `global_frame=True` 且非 netforce 路径。本项目 feet 使用 netforce，nonfoot 未启用 global_frame，因此该旋转修复不直接改变现有传感器的转换路径。
- RSL-RL 5.2 的 GaussianDistribution 默认将 std 限制到 **[1e-6, 1e6]**；5.0.1 没有此限制。旧 checkpoint 和此次训练在正常范围内，未改策略网络、损失、PPO 参数或 std 配置，也未启用 torch.compile。仍不能保证极端 std 状态下完全等价。
- 上游 stepping-stones 的几何算法有修复，可能改变独立地形预览中该选项的形状；三个训练/Play任务均未使用它。未新增训练地形。

## 实测结果

以下为清理前已执行的历史验证结果。按用户要求，迁移专用测试脚本、回归测试文件、基线快照和 `docs/migration_1_4/` 中的测试输出已删除；本节保留结论，不代表这些专项测试仍可直接重跑。原有测试、运行代码及 `logs/` 中的训练日志/checkpoint 均保留。

清理后使用独立1.4环境执行 `uv run --no-sync python -m unittest discover -s tests -v`，剩余12项测试全部通过；已移除文档中的失效脚本命令，运行代码没有引用被删除的工具。

后续用户实测发现手柄模式Viser初始化报 `create_gui() got an unexpected keyword argument 'on_change'`。已补齐项目手柄指令的两个新版GUI参数；通过已安装1.4的真实CommandManager分发调用，使用模拟GUI验证了传入回调和默认参数两种路径。此检查未启动真实Viser服务，也未验证实体手柄输入；此前普通Play验证不覆盖手柄模式。

升级前：依赖检查通过、原10项单元测试通过、三任务 CPU 16环境 reset/step通过；Flat 完成2次 PPO更新；旧 Flat checkpoint 的原版 Play/Viser 完成16步并返回 HTTP200。旧环境并非损坏；初始 CUDA 不可见是沙箱设备隔离，宿主机 CUDA 正常但被原训练占用。

| 测试 | 结果 | 证据/限制 |
| --- | --- | --- |
| A：基本环境 | **CPU通过** | Flat/Rough/Stairs 各16环境、100步；观测/奖励/qpos/qvel/qacc/action 有限；部分reset不改其他world qpos；timeout/done契约通过。 |
| B：16→128→512 GPU | **未执行** | 原训练持续占用GPU，可用显存306MiB。CUDA Graph、GPU OOM、GPU SPS、GPU接触稳定性均未验收。 |
| C：现有平地/粗糙/楼梯 | **CPU有限步通过** | 保持原地形规模；没有清除NaN、强制reset修补或物理调参。正常任务termination仍启用；零动作并非已训练策略的长时运动验证。 |
| C：Cylinder–Box、Box–Mesh、Cylinder–Mesh | **CPU夹具通过** | 新旧各200步，比较native MuJoCo与Warp CPU，状态有限并落稳，最终位置与native误差<5mm；没有验证CPU/GPU一致性。 |
| D：新训练 | **CPU通过** | 三任务各3次有效PPO更新、每次24步/环境；actor和critic权重均改变；Loss和TensorBoard全部标量有限；checkpoint正常保存。 |
| D：旧模型续训 | **CPU通过** | Stairs旧model_8500加载actor/critic/optimizer并恢复迭代，执行8500～8502更新，在新日志目录保存model_8502。 |
| E：旧模型Play | **CPU/Viser服务通过** | Flat16步、Rough100步、Stairs100步，实际Play入口、strict actor加载、有限动作/观测/奖励、场景同步和HTTP200；没有浏览器人工运动/画面审查。 |
| E：完整checkpoint加载 | **CPU通过** | Stairs 16环境、100步，严格加载actor/critic/optimizer，partial reset与timeout通过。 |
| E：默认导出 | **通过** | 仅对新目录中的checkpoint副本执行：TorchScript实际推理[2,135]→[2,12]，ONNX checker通过，元数据保留。没有执行ONNX Runtime数值对齐。 |
| E：地形预览 | **初始化通过** | 原有预览入口完成模型编译和本机Viser初始化后自动关闭。 |
| F：回归 | **15项通过** | 独立延迟/部分reset/零延迟、全部原课程测试、编译机器人参数、XML/OBJ哈希、有序配置、种子42完整地形几何及出生点。 |

PPO权重的实际变化（model_0到model_2，续训为8500到8502）：

| 任务 | Actor最大权重变化 | Critic最大权重变化 | TensorBoard标量标签 |
| --- | --- | --- | --- |
| Flat | 0.00503762 | 0.00561532 | 37 |
| Rough | 0.00822557 | 0.00903868 | 38 |
| Stairs | 0.00438337 | 0.00557327 | 15 |
| Stairs旧模型续训 | 0.00153570 | 0.00340555 | 15 |

不同任务episode长度和短运行内完成的episode数不同，日志标签数不能用来比较训练效果。
碰撞夹具新版本Cylinder–Mesh：native最终z=0.1999101，Warp CPU最终z=0.1979178；旧版分别0.1980031与0.1979018。约2mm偏差表明不能将本次升级描述为物理结果严格一致。

迁移专项测试的原始 JSON 和文本输出已清理，关键数值保留在本报告中。CPU SPS包含当时机器运行条件和测试开销，不是GPU吞吐基准。

相同seed=42、16环境、100个零动作控制步的原/新版观测补充：

| 任务 | 最大绝对qacc（旧→新） | 最大绝对qvel（旧→新） | 正常任务终止计数（旧→新） |
| --- | --- | --- | --- |
| Flat | 1926.04→1925.67 | 5.499→7.408 | 29→27 |
| Rough | 1946.77→1946.65 | 5.591→7.799 | 37→37 |
| Stairs | 823.39→1065.71 | 5.448→7.163 | 0→0 |

root高度范围接近，但速度峰值和楼梯加速度峰值并非相同。数值有限与资产一致不等于动力学轨迹等价；升级后接触求解、首帧指令更新和随机序列消耗均可能影响轨迹。没有为压低这些数值修改物理参数。需要空闲GPU上的长时策略回放与接触审查来进一步判断影响，未宣称已完成轮足穿透/视觉运动的全面检查。

## 修改文件清单

| 文件 | 原因 |
| --- | --- |
| `pyproject.toml` | MJLab固定1.4.0、官方MuJoCo/MuJoCo-Warp兼容范围、mjviser0.0.14约束；保留Torch/Warp固定值。 |
| `uv.lock` | 增量解析并锁定发行包、哈希与依赖；没有全量升级。 |
| `.gitignore` | 忽略独立验证环境 `.venv-mjlab-1.4/`。 |
| `src/assets/robots/unitree_go2/go2_constants.py` | 移除失效update_assets调用，原生资源加载，显式保留frictionloss=0。 |
| `src/tasks/velocity/config/go2/common.py` | 使用原生BuiltinPositionActuatorCfg内联延迟，接受官方共享延迟分组；保留原PD配置及延迟参数。 |
| `src/tasks/velocity/actuator_compat.py`（已删除） | 按用户要求改用官方融合路径，移除独立分组适配。 |
| `src/tasks/velocity/config/go2/rough.py` | 接触容量35→None，修复真实Play初始化溢出。 |
| `src/terrains/mjlab_compat.py`（已删除） | 按用户要求移除旧地形布局与环境分配兼容层，采用1.4默认机制。 |
| `scripts/train.py` | 直接传入任务配置，采用默认地形机制；checkpoint按选定device恢复。 |
| `scripts/play.py` | 直接传入任务配置，采用默认地形机制；其余Play流程保持。 |
| `src/playback/gamepad_command.py` | 补齐1.4 `create_gui` 的 `on_change`、`request_action` 可选参数，修复手柄模式Viser初始化TypeError。提示面板无需调用GUI回调，手柄速度映射保持原样。 |
| `scripts/visualize_terrain.py` | 迁移已删除的网格转换函数，保留旧预览菜单。 |
| `tests/test_joint_delay.py` | 通过真实BuiltinActuatorGroup.apply_controls检查共享延迟、控制索引、部分reset、更新周期和零延迟，保留编译机器人参数回归。 |
| `README.md` | 新环境使用方式、兼容器说明；更正原已要求显式True的训练布尔参数示例。 |
| `MJLAB_1_4_MIGRATION_PLAN.md` / 本报告 | 迁移依据、风险、执行结果、复现及回退。 |
| `docs/migration_1_4/`（已删除） | 按用户要求清理全部迁移中间产物：依赖备份副本、官方元数据、依赖安装/检查记录、上游PPO差异以及此前的测试输出。 |

未改变奖励/终止/课程函数、PPO配置文件、机器人XML/OBJ，也未引入任何相机、视觉、网络结构或新算法。

Train/Play及外部脚本现在均直接使用 `load_env_cfg` + `ManagerBasedRlEnv`，无需地形转换。训练params中的 `num_cols` 是声明字段；在1.4课程模式下实际列数由地形条目数决定，随机Play模式才使用该字段。已启动的训练不会热更新地图，下次启动才应用这一变更。

## 可复现验证

以下命令在项目根目录执行。无GPU余量时只能运行CPU部分：

```bash
export UV_PROJECT_ENVIRONMENT=.venv-mjlab-1.4
export MPLCONFIGDIR=/tmp/dog-mjlab-mpl
export XDG_CACHE_HOME=/tmp/dog-mjlab-cache
uv sync --locked
uv run python scripts/list_envs.py
uv run python -m unittest discover -s tests -v
# 三个任务分别执行；保持原PPO超参数，仅减小环境数和总迭代数。
uv run python scripts/train.py Unitree-Go2-Flat \
  --gpu-ids None --env.scene.num-envs 16 \
  --agent.max-iterations 3 --agent.run-name migration_verify_cpu
uv run python scripts/train.py Unitree-Go2-Rough \
  --gpu-ids None --env.scene.num-envs 16 \
  --agent.max-iterations 3 --agent.run-name migration_verify_cpu
uv run python scripts/train.py Unitree-Go2-Stairs \
  --gpu-ids None --env.scene.num-envs 16 \
  --agent.max-iterations 3 --agent.run-name migration_verify_cpu

# 实际旧checkpoint续训；输出在新run目录，不写回旧run。
uv run python scripts/train.py Unitree-Go2-Stairs \
  --gpu-ids None --env.scene.num-envs 16 --agent.max-iterations 3 \
  --agent.resume True \
  --agent.load-run 2026-11-15_14-47-37_stairs_adaptive \
  --agent.load-checkpoint model_8500.pt \
  --agent.run-name migration_resume_verify_cpu
```

使用原有Play入口进行人工检查（持续运行，结束时按 Ctrl+C）：

```bash
# 打开持续运行的原有Play供浏览器人工审查；默认不覆盖旧导出。
uv run python scripts/play.py Unitree-Go2-Stairs \
  --checkpoint-file logs/rsl_rl/go2_stairs/2026-11-15_14-47-37_stairs_adaptive/model_8500.pt \
  --num-envs 1 --device cpu --viewer viser --no-export
```

导出验证使用了副本 `logs/migration_1_4/export_stairs/model_8500.pt`；其 `exported/` 下有新 `policy.pt` / `policy.onnx`。重复验证时使用新的副本目录，在原Play入口指定副本checkpoint并省略 `--no-export`。不要对历史checkpoint目录直接重复默认导出，原Play会覆盖同名导出文件。

GPU空闲后按顺序执行，每级结束后观察显存、SPS及稳定性，再决定是否继续下一级（不是无条件循环）：

```bash
nvidia-smi
# 先用16环境检查，确认稳定且显存余量足够后再分别尝试128和512。
# 对Flat/Rough也重复所能安全承受的级别。
uv run python scripts/train.py Unitree-Go2-Stairs \
  --env.scene.num-envs 16 --agent.max-iterations 3 \
  --agent.run-name migration_verify_gpu
```

迁移专用GPU检查脚本已删除；以上原训练入口不包含该脚本的显存余量预检，启动前需自行检查可用显存。Torch峰值显存不含全部Warp分配，需同时观察nvidia-smi。这些命令不能替代专项碰撞、逐步有限值及CPU/GPU一致性验证，相关GPU验收仍待完成。

升级前基线可在独立目录复现：从基线提交 `51a5bdecbdd2e675f8987d44851bb5765521663a` 使用 `git archive` 提取项目及其 `pyproject.toml`、`uv.lock`，在独立目录通过uv建立旧环境，通过原训练/Play入口验证。迁移专用快照和 `--legacy` 检查工具已清理，若需重做专项对比须重新准备工具。不要在已改代码上直接用旧解释器导入 `src.tasks`，新版适配器需要1.4 API。

## 剩余事项及回退

1. 原训练结束并释放GPU后，完成16→128→512的安全容量递增、CUDA Graph和GPU接触/地形检查，以及GPU PPO/Play验证。**目前完整验收尚未达成。**
2. 用旧策略进行足够长的GPU回放和浏览器人工观察，特别关注Cylinder–Box、台阶接触、速度/加速度峰值以及足端穿透；现有CPU数据不能排除罕见失稳，也不能证明策略长期性能不变。
3. 原训练结束后才可选择更新默认环境：确认旧进程已经退出，`unset UV_PROJECT_ENVIRONMENT`，执行 `uv sync --locked`，再核对默认`uv run`导入版本和路径。这一步本次未执行。
4. RSL-RL的std边界、MuJoCo MULTICCD和reset派生command差异已经记录；未绕过或修改上游。训练收敛、多GPU、手柄硬件、浏览器画面和训练视频/EGL未验收。
5. 原Train入口使用 `TYRO_FLAGS.FlagConversionOff`，训练布尔参数必须有True/False；原分两阶段的参数解析会使部分任务`--help`仅显示顶层帮助。这是旧代码已有行为，未扩展CLI功能。

回退依据为 Git 基线提交 `51a5bdecbdd2e675f8987d44851bb5765521663a`。删除备份副本前，已确认其内容与该提交中的 `pyproject.toml`、`uv.lock` 逐字节一致。只恢复依赖而保留新适配代码不能形成可运行的1.2项目；回退需要对应的旧源码和旧依赖。建议在独立目录检出基线提交再`uv sync --locked`，或在确认后按本报告修改清单逐文件恢复，不使用覆盖全部工作区的reset。后续默认 `.venv` 已同步为 MJLab 1.4.0，不能再用作1.2环境回退；需要在独立目录重建旧环境。`logs/` 中的训练日志与checkpoint未清理。
