# stairs_depth 实施方案

当前范围按用户后续指示收敛为：**保留 P-BFM 的逐帧共享 CNN 和深度处理，不使用 GRU，在现有 tasks 中构建独立 stairs_depth 任务，复用原生 PPO、Critic、Runner 和原 Actor MLP 隐藏层。** 不再移植整套 P-BFM Actor-Critic 或辅助算法。

参考源码固定为 RoboParty/P-BFM `2aa985ac50162e446532d1e7231f81902c221e49`，最终 `pbfm/configs/legacy_large.json`。不改 MJLab1.4.0、依赖锁文件、机器人动力学、奖励、课程、动作语义。

1. `src/tasks/velocity/config/go2/stairs_depth.py` 从原 stairs 配置创建任务，只增加独立深度观测组，默认训练16环境、播放1环境。注册 `Unitree-Go2-Stairs-Depth`，日志写入 `go2_stairs_depth`。
2. `src/perception/` 复用并容纳相机/预处理/历史组件；小型环境子类仅负责深度缓存刷新和 reset，不重建原本体观测或更改物理 step。
3. `src/tasks/velocity/rl/depth_encoder.py` 保留共享单帧 CNN：三层卷积、2×4平均池化、512→256投影。把 `[B,8,18,32]` 变为 `[B×8,1,18,32]` 编码，再按旧到新拼接为2048维；不使用时间循环网络。
4. 通过 RSL-RL `CNNModel` 的 `cnns` 注入接口接入上述模块。Actor输入为原135维本体观测+2048维深度特征，隐藏层512/256/128；Critic保留777维输入和原MLP；PPO及Runner复用原实现。
5. 删除旧的自定义PPO、残差Actor/Critic、速度估计器、特殊Runner和多余本体历史逻辑。旧日志、checkpoint不删除，不为不兼容权重做静默转换。
6. 验证源码CNN数值一致性、reset/历史、梯度、PPO更新、导出、Train/Play入口、Viser和原无视觉任务。所有短测只验证运行，不代表视觉学习有效或跨阶收敛。

结果和可复现命令见 [实施报告](PBFM_DEPTH_REPRODUCTION_REPORT.md)。

## 感知代码组织更新

按用户要求，直接保留 `src/perception/depth_camera.py` 和 `instinct_direct_depth.py` 的 P-BFM 原名及实现；Go2 外参集中到 `stairs_depth.py`，环境侧仅连接初始化、reset/step和观测输出。早期独立相机分支及通用相机开关已移除，无视觉任务继续使用原生环境。整理前后对照及训练/Play回归见[报告末节](PBFM_DEPTH_REPRODUCTION_REPORT.md#按上游原文件名整理感知模块2026-11-16)。
