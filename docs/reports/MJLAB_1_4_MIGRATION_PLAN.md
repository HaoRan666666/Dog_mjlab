# MJLab 1.4.0 迁移方案

## 原始状态（2026-11-16）

- 仓库：`/home/xhr/Dog_mjlab`，分支 `main`，提交 `51a5bdecbdd2e675f8987d44851bb5765521663a`；开始时工作区干净，无 AGENTS.md。
- Python 3.11.14、uv 0.9.5，项目 editable；MJLab 是 PyPI wheel，未使用本地源码覆盖。
- MJLab 1.2.0 / MuJoCo 3.5.0 / MuJoCo-Warp 3.5.0 / Warp 1.12.0 / PyTorch 2.7.1+cu128 / RSL-RL 5.0.1 / Viser 1.1.1。
- `uv pip check` 通过；任务注册和现有 10 个 unittest 通过。旧环境 Flat、16 环境、CPU 已成功 reset 和 step；actor 47、critic 74、action 12。
- RTX 4070 Laptop GPU，8188 MiB，驱动 570.195.03，CUDA 12.8。沙箱内不可见设备，宿主机可见。
- 原训练 PID 22799 正在使用 `.venv`，1024 个 Stairs 环境，约 6870 MiB；可用显存约 0.5 GiB。不得停止训练或更新其运行环境。先用 `.venv-mjlab-1.4` 独立验证；若训练尚未结束，默认环境切换和 GPU 验收留为明确未完成项。
- 实际入口：`scripts/train.py`、`scripts/play.py`；另有 `list_envs.py`、`visualize_terrain.py`。现有 logs 约 2.4 GiB，全部保留。
- 迁移中间文件已按用户要求全部清理，包括依赖备份副本、下载资料、过程日志和测试快照。清理前已确认两个依赖备份与基线提交逐字节一致，可从上述 Git 提交恢复原始 `pyproject.toml` 和 `uv.lock`；历史验证结论见迁移报告。

## 精确目标与官方来源

- https://github.com/mujocolab/mjlab/releases/tag/v1.4.0
- https://github.com/mujocolab/mjlab/releases/tag/v1.3.0 （跨版本迁移必须同时检查）
- https://github.com/mujocolab/mjlab/tree/4360096b49c1bcc478668c11ce7d458db747e49d （v1.4.0 tag）
- https://pypi.org/pypi/mjlab/1.4.0/json

官方 1.4.0 源码及 wheel 元数据要求：`mujoco~=3.8.0`、`mujoco-warp>=3.8.0.3,~=3.8.0`、`warp-lang>=1.12.0`、`torch>=2.7.0`、`rsl-rl-lib==5.2.0`、`mjviser>=0.0.14`。
现有 MuJoCo/MuJoCo-Warp 3.5.0 固定值与其冲突，须调整到官方支持范围。保留 Torch 2.7.1 的 cu128 来源与 Warp 1.12.0，不使用全量 upgrade，不继承上游开发用 git/nightly sources。

## 兼容性重点与步骤

1. 完成旧版配置、物理模型、reset/step、CPU PPO 与 checkpoint 基线；CPU 结果不代替 GPU 验收。
2. 阅读准确 tag 源码，比较环境和各 manager 生命周期、Entity/Scene、Action、延迟、地形、接触、RL wrapper 与 viewer。
3. `DelayedActuatorCfg` 在1.3被移除。按用户后续选择，使用原生 `BuiltinPositionActuatorCfg` 内联延迟字段，接受1.4融合后的每环境12关节共享延迟；保持0/1/2物理步、每4子步采样和原PD参数，移除独立分组适配并更新现有测试。
4. 地形 1.3 改变了 curriculum 下列分配语义：初次迁移曾用兼容层保留旧布局。用户后续明确选择完全采用1.4默认地形机制，因此移除列展开和初始分配适配；保留原地形类型、权重、难度范围及项目课程升降级规则。
5. 1.4 新增 reward/termination/metrics `(num_envs,)` 校验，真实运行检查项目各项返回值。
6. MuJoCo 3.8 MULTICCD 恒启用、接触力全局坐标修复和 reset 时 command compute 是上游行为差异；不修改上游，不通过调整物理参数掩盖。逐项评估并记录不可完全等价的边界。
7. RSL-RL 5.2 保持项目 actor/critic、PPO 超参数；验证老 checkpoint 严格加载、有效参数更新和保存、TensorBoard。
8. Viser 已迁移到 mjviser，检查 Play、地形预览的失效私有转换 API，保持现有功能。
9. 使用 uv 更新 lock，并在独立环境 `UV_PROJECT_ENVIRONMENT=.venv-mjlab-1.4 uv sync`。记录实际导入位置、pip show、tree、依赖检查。
10. 重跑配置/物理模型快照和原有测试，小规模 CPU 实测；GPU 有安全余量后才按 16→128→512 递增。独立日志目录，不覆盖历史训练资产。

## 风险与验收边界

- 活跃训练资产优先，不更新它使用的 `.venv`，不并发挤占显存，不结束他人进程。
- 上游接触算法、地形和随机采样实现变化意味着相同 seed 不保证逐步数值相同；静态一致不能宣称动力学完全一致。
- 项目是有足 Go2，需先确认是否实际存在轮子及 Cylinder-Box 接触，不能把未覆盖几何组合写成通过。
- 短期 PPO 更新只验证接口和数值可用性，不证明收敛或旧策略行为等价。
- 最终报告逐项标识通过、失败、未执行和原因，附可复现命令与回退路径。

## 源码核对后的执行修订

- 已确认安装 wheel 的全部 Python 源码与上述 v1.4.0 tag 一致；wheel SHA256 为 `fe0ba580857d85bfcdb8cf89c9ec71e3c29c89c744de1bb524e7276eb5cff4bc`。
- 初次迁移曾通过项目Actuator适配器保持三组独立延迟。用户后续要求采用新版原生机制，现已移除该适配器，直接使用官方BuiltinPositionActuatorCfg和融合延迟路径；共享采样是明确接受的行为变化，控制增益和延迟范围保持。
- 初次迁移的地形兼容层曾通过固定种子的几何/出生点比较。用户后续授权移除该兼容层，当前训练使用1.4一类型一列及按权重分配环境：Stairs 20×3、Rough 10×7；Play随机5×5。旧布局一致性结论仅属于历史验证，不再适用于当前训练地图。
- 移除的 `update_assets` 改为 MuJoCo 3.8 的原生 `MjSpec.from_file` 资源解析。编译后机器人数组和资源哈希回归通过。
- 实际解析为 MuJoCo/MuJoCo-Warp 3.8.1。mjviser 0.0.17 会引入 `mujoco-core==4.0.1`，已在安装完成前排除，选用官方要求的 0.0.14；其他兼容的旧依赖均保留。
- Rough Play 实测出现 `nconmax must be >= 36`，将固定 35 改为自动容量 None；无碰撞过滤、求解器或动力学参数修改。
- RSL-RL 5.2.0 的 GaussianDistribution 默认增加 `[1e-6, 1e6]` std 限制，这是强制依赖带来的边界行为变化。未修改项目 PPO 参数或上游实现，不能宣称与 5.0.1 在所有数值状态完全等价。
- Train 的旧 checkpoint 跨设备续训原先没有 map_location；为实际 CPU 验证补上所选运行设备映射，旧 CUDA checkpoint 已成功恢复并更新。
- 网络下载曾超时，增加 `UV_HTTP_TIMEOUT=300` 后通过 uv 完成同一锁文件安装；未换用 git/nightly 源，也未使用 pip 安装。
- GPU 训练 PID 22799 持续运行。最终仍采用独立新环境，默认 `.venv`、GPU 扩容和 CUDA Graph 验收保持待完成。详见最终报告。
