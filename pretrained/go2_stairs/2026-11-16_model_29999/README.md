# Go2 楼梯训练模型

- 任务：`Unitree-Go2-Stairs`
- Checkpoint：`model_29999.pt`（训练 checkpoint，可用于播放和续训）
- 来源：`logs/rsl_rl/go2_stairs/2026-11-16_22-12-33_stairs_adaptive/model_29999.pt`
- 训练代码 commit：`9f6cecb59cdda0eb26cc64fe19cde78e2edf7629`，训练启动时工作区干净（见 `git/Dog_mjlab.diff`）。
- 保存原因：用户指定保留；尚未独立评估或确认是最佳模型。
- `params/`：训练时环境与算法配置快照。
- `SHA256SUMS`：模型、配置和训练代码记录的 SHA-256 校验值。

## 播放

在项目根目录、与训练兼容的代码及依赖环境中执行：

```bash
uv run python scripts/play.py Unitree-Go2-Stairs \
  --checkpoint-file pretrained/go2_stairs/2026-11-16_model_29999/model_29999.pt \
  --num-envs 16 --viewer viser --no-export
```

播放加载代码中的任务配置，不会自动读取此处备份的 YAML。

## 完整性校验

在此模型目录执行：

```bash
sha256sum -c SHA256SUMS
```
