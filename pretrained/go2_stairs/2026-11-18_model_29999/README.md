# Go2 楼梯训练模型

- 任务：`Unitree-Go2-Stairs`
- Checkpoint：`model_29999.pt`（训练 checkpoint，可用于播放和续训）
- 来源：`logs/rsl_rl/go2_stairs/2026-11-18_02-28-10_stairs_orientation_03/model_29999.pt`
- 训练代码 commit：`2c259196f35135391fbbf9b6584a0c5fad874a00`；启动时存在未提交修改，详见 `git/Dog_mjlab.diff`。
- 保存原因：用户指定替换原预训练模型；尚未进行独立运动性能评估。
- `params/`：本次训练的环境与算法配置快照，`body_orientation_l2` 权重为 `-0.3`。
- `exported/`：由本 checkpoint 重新生成的 TorchScript 和 ONNX 策略，包含观测归一化；输入为 `[1,135]`，输出为 `[1,12]`。
- 导出验证：严格加载权重、检查 actor/critic 权重有限性、ONNX 模型检查，以及三组输入的 PyTorch/TorchScript/ONNX 输出一致性检查。
- ONNX 的机器人与输入元数据沿用旧模型；已核对两次环境配置仅上述奖励权重不同，并更新 `run_path`。
- `SHA256SUMS`：checkpoint、导出模型、配置和训练代码记录的 SHA-256 校验值。

## 播放

在项目根目录执行：

```bash
./run_play.sh Unitree-Go2-Stairs \
  --checkpoint-file pretrained/go2_stairs/2026-11-18_model_29999/model_29999.pt \
  --num-envs 16 --viewer viser --no-export
```

播放加载代码中的任务配置，不会自动读取此处备份的 YAML。

## 完整性校验

在此模型目录执行：

```bash
sha256sum -c SHA256SUMS
```
