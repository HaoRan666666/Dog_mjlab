# 梅花桩合并冲突解决报告

以 `main` 的 `3c3c0f7` 为基线，合并 `feat/extreme-parkour-stones-teacher` 的 `78f037a`。开始检查时，三个已登记工作树均无未合并索引项，`main` 尚未包含该分支。先在独立副本复现了实际 Git 合并，Git 识别出三个冲突文件。

## 冲突处理

| 冲突文件 | 双方功能与解决方式 |
| --- | --- |
| `scripts/extreme_parkour_gap_student/train.py` | Git 将梅花桩分支对旧 Gap Student 脚本的修改映射到了 main 的新路径。沿用 main 的深度噪声开关和续训相机契约检查，通过梅花桩的任务参数选择地形、Teacher 校验、课程默认列数、日志目录和保存格式。环境使用已确认的相机配置。两套入口继续使用同一蒸馏循环，沿用各自默认训练参数。 |
| `scripts/play.py` | 保留 main 的固定台阶高度、Gap 固定等级、模型归档路径校验和导出目录。按命令配置类型为 Stones Teacher 增加固定速度及 L0–L4 选项，Gap 继续使用原来的 L0–L9 和地形生成器。 |
| `src/parkour_student/checkpoint.py` | 保留 main 的档案路径校验和旧 `rp1_pufo` 配置迁移。合入 Stones Teacher 任务标记、独立 Student 格式标识和按任务读取的 Actor 配置。保留 Gap 的版本号与格式、权重键/形状/类型校验和 Teacher 权重哈希。 |

自动合并后也检查了共享环境和调用者。Stones Student 的训练及播放包装脚本已连接到 main 的新 Gap Student 路径。Student 环境按任务选择各自的 Teacher 配置，再添加深度观测。梅花桩分支对 Gap 脚尖边缘计数的无调用者提取被移除，Gap 边缘奖励保持原公式，Stones 则依据桩面几何与真实支撑接触计算。梅花桩工作树四处未提交改动提供的噪声功能已由 main 的 `apply_depth_noise` 和训练入口覆盖，噪声实现主体逐行一致，旧噪声标识通过读取迁移兼容。

## 共用模块与任务边界

- Gap 和 Stones 共用 `ParkourActor`、历史编码、三维基座速度估计、`ParkourStudent`、`Distiller` 与相机处理。Teacher 观测 614 维，Critic 观测 647 维，Parkour Actor 输入 100 维，动作 12 维。Student 从 `10 × 43` 历史获得 20 维动态特征，其浮点相机输入为 `1 × 58 × 87`，512 维 GRU 状态跨新帧保留，环境重置时清零。速度默认读取仿真真值，Student 播放可选复制的估计器。
- Stones 复用 Go2 控制、观测装配与 PPO，在独立配置中设置箱体地形、接触传感器、五级课程、奖励和终止条件。Gap 的配置、MDP、地形、算法和公共 Student 网络均与合并前 main 一致。Stones PPO 保留任务标记和无重置时的空指标处理。
- 视觉台阶沿用自身 PPO、传感器配置与 Actor。Actor 的 `2 × 23 × 44` uint8 深度栈在一次前向内经共享帧 CNN 和 256 维 GRU 聚合。Parkour Student 的单帧相机、循环状态和权重形状是另一套模型契约。两者继续共享底层相机与噪声实现。
- 保留 Stones Teacher 旧归档 `model_10000.pt` 和校验文件，模型清单默认仍使用 v1.0.0 的 `model_15000.pt`。现有 Student 权重从本地训练或归档路径加载。

## 验证结果

| 范围 | CPU 验证 |
| --- | --- |
| 视觉台阶 | 注册、训练 CLI、固定 20 cm 台阶、环境与 Actor/Critic 初始化、严格加载 28000 轮 Actor checkpoint、8 个仿真控制步。实际观测为 Actor 135 维、Critic 777 维，另有两帧深度输入。 |
| 沟壑 | Teacher 注册、训练 CLI、L9 环境与 Actor/Critic 初始化、严格加载 15000 轮 Teacher checkpoint、8 步。无噪声和带噪声 Student checkpoint 分别经正式 headless 入口运行 8 步。 |
| 梅花桩 | Teacher 注册、训练 CLI、L4 环境与 Actor/Critic 初始化、严格加载 10000 和 15000 轮 Teacher checkpoint，各运行 8 步。8000 轮无噪声和 15000 轮旧噪声标识的 Student checkpoint 各运行 8 步。 |
| 训练和回归 | `./scripts/run_python.sh -m unittest discover -s tests -p 'test_extreme_parkour_*.py' -v` 通过全部 38 项，包括 Stones Teacher PPO 更新及 checkpoint 往返、课程、接触、奖励和相机时序。Stones Student 正式训练入口使用真实 Teacher 蒸馏 1 轮，每轮 5 步，保存后不显式指定噪声参数续训至第 2 轮。评估入口的参数解析通过。 |

通用播放测试在 viewer 边界以无界面回调步进，逐步检查动作与奖励为有限值。Student 短步通过其正式无界面模式验证。GPU、GUI、模型重新导出、长程训练和整段赛道成功率未测。旧权重通过加载与短步验证，训练快照差异仍可能影响长程表现。
