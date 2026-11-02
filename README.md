# Dog-mjlab · 训练框架

使用 MJLab + MuJoCo Warp + RSL-RL PPO，支持四足机器人平地和崎岖地形速度跟踪。


## 1. 安装环境

- 环境要求：Linux、Python 3.11、uv，以及支持 CUDA 12.8 的 NVIDIA GPU 驱动。
- 以下命令在项目根目录执行；`uv run` 自动使用 `.venv`，无需手动激活。

```bash
uv sync
uv run python scripts/list_envs.py
```

## 2. 训练与日志

- `Unitree-Go2-Flat`：平地速度跟踪。
- `Unitree-Go2-Rough`：崎岖地形速度跟踪。
- `Unitree-Go2-Stairs`：仅上台阶 70%、下台阶 20%、平地 10%；台阶高度 0.01～0.2 m，训练共 10 个等级（0～9），每级在对应高度区间内随机采样。台阶宽度等其余尺寸沿用 Rough。
- 默认使用 TensorBoard，可加 `--agent.logger wandb` 切换日志后端。

```bash
# 平地 / 崎岖地形
uv run python scripts/train.py Unitree-Go2-Flat --agent.run-name flat
uv run python scripts/train.py Unitree-Go2-Rough --agent.run-name rough
uv run python scripts/train.py Unitree-Go2-Stairs --agent.run-name stairs

# 查看训练日志
uv run tensorboard --logdir logs/rsl_rl
```

## 3. 模型保存与续训

- 平地保存目录：`logs/rsl_rl/go2_flat/<run>/`。
- 崎岖地形保存目录：`logs/rsl_rl/go2_rough/<run>/`。
- 台阶地形保存目录：`logs/rsl_rl/go2_stairs/<run>/`。
- 保存时机：默认每 500 次迭代及训练结束时保存 checkpoint。
- 配置快照：运行目录下的 `params/`。

TensorBoard 的 `--logdir logs/rsl_rl` 可同时查看所有任务；仅查看 Rough 时使用 `--logdir logs/rsl_rl/go2_rough`。已有日志保持原位置，正在运行的训练仍写入启动时的目录。

Stairs 使用上游正金字塔台阶、倒金字塔台阶和平地；比例表示地形类型分配，不保证机器人始终朝上或朝下行走。训练的 20 列分别分配为 14/4/2 列，播放模式按该比例随机采样，实际数量可能浮动。

断点续训示例（替换运行目录和 checkpoint 文件名）：

```bash
uv run python scripts/train.py Unitree-Go2-Rough \
  --agent.resume --agent.load-run '<run>' --agent.load-checkpoint 'model_500.pt'
```

续训默认从对应任务目录查找；若要从旧 `go2_velocity` 目录续训，添加 `--agent.experiment-name go2_velocity`（新日志也会写入该目录）。旧 checkpoint 仍可通过完整路径播放。

## 4. 策略播放

- 将运行目录和模型文件名替换为实际值，任务须与训练时一致。
- 浏览器查看：使用 `--viewer viser`，打开终端输出的地址。
- 桌面窗口：使用 `--viewer native`。

```bash
uv run python scripts/play.py Unitree-Go2-Flat \
  --checkpoint-file 'logs/rsl_rl/go2_flat/<flat_run>/model_4999.pt' \
  --num-envs 1 --viewer viser

uv run python scripts/play.py Unitree-Go2-Rough \
  --checkpoint-file 'logs/rsl_rl/go2_rough/<rough_run>/model_4999.pt' \
  --num-envs 1 --viewer viser
```

## 5. 模型导出

播放默认在打开 Viewer 前导出以下文件，均包含策略的观测归一化：

- `<run>/exported/policy.onnx`：ONNX 推理模型，附带环境元数据。
- `<run>/exported/policy.pt`：TorchScript 推理模型，不是训练 checkpoint。

- 添加 `--no-export` 可跳过导出。
- 同一运行目录再次导出会覆盖这两个文件。
- 训练期间不导出，历史目录根部的旧 `policy.onnx` 不会更新。

## 6. 地形预览

地形预览无需 checkpoint，可在浏览器中调整地形参数、难度并选择 `Unitree Go2` 静态模型：

```bash
uv run python scripts/visualize_terrain.py
```

## 7. 配置位置

- 训练与环境配置：`src/tasks/velocity/config/go2/`。
- 机器人模型：`src/assets/robots/unitree_go2/`。
- 通用地形预设：`src/terrains/config.py`，可供不同机器人和任务复用；机器人环境配置负责选择地形及设置训练/播放参数。
- 更多命令参数：使用 `--help` 查看。

## 参考

- [Unitree RL MJLab](https://github.com/unitreerobotics/unitree_rl_mjlab)
