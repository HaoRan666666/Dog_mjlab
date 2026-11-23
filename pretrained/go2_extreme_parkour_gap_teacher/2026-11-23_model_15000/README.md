# Go2 Extreme Parkour Gap Teacher 训练模型

- 任务为 `Unitree-Go2-Extreme-Parkour-Gap-Teacher`，训练地形为六沟壑赛道。
- `model_15000.pt` 是训练 checkpoint，可用于播放、续训和 Student 蒸馏。原始文件位于 `logs/rsl_rl/go2_extreme_parkour_gap_teacher/2026-11-23_03-15-39_gap_teacher_stairs_dr/model_15000.pt`。
- `params/env.yaml` 和 `params/agent.yaml` 是该次运行保存的环境与算法快照。训练使用 4096 个环境，`nconmax=48`，每轮 24 个控制步，seed 为 1。
- `git/Dog_mjlab_parkour.diff` 记录训练启动时的代码状态。提交为 `43f5958c9d845b26f22a73add25629f0b24ea9c0`，当时工作区干净。
- `exported/policy.pt` 和 `exported/policy.onnx` 由此 checkpoint 导出，输入为 `[1,614]`，输出为 `[1,12]`。ONNX 包含关节顺序、控制参数和观测元数据。
- 验证覆盖 Actor 和 Critic 严格加载与权重有限性、ONNX 模型检查，以及三组仿真观测的 PyTorch、TorchScript 和 ONNX 动作一致性。跨沟表现需用独立评估测量。
- `SHA256SUMS` 包含 checkpoint、导出策略、训练参数和 Git 记录的校验值。

## 播放

在项目根目录运行。播放从当前代码读取任务配置，归档 YAML 用于保留训练参数。

```bash
./run_play.sh Unitree-Go2-Extreme-Parkour-Gap-Teacher \
  --checkpoint-file pretrained/go2_extreme_parkour_gap_teacher/2026-11-23_model_15000/model_15000.pt \
  --num-envs 1 --viewer viser --no-export
```

## 完整性校验

在此模型目录运行。

```bash
sha256sum -c SHA256SUMS
```
