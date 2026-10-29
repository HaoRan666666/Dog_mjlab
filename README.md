# Dog MJLab · Go2 训练框架

基于 [Unitree RL MJLab](https://github.com/unitreerobotics/unitree_rl_mjlab) 本地无修改源码
`1425b15f73bd4095f0df53709d7c389c3eb9e790` 复制、精简。保留原始 `src` 包、任务注册、
MJLab + MuJoCo Warp + RSL-RL PPO 流程及 Go2 全部参数。原项目 Apache-2.0 许可证保留于 [LICENCE](LICENCE)。
本次修改范围和实测结果见 [docs/validation.md](docs/validation.md)，原始文件校验见 [来源清单](docs/source-manifest.json)。

```text
.
├── pyproject.toml / uv.lock / .python-version
├── LICENCE
├── scripts/
│   ├── train.py / play.py       # 上游入口，最小清理
│   ├── list_envs.py             # 枚举本项目任务
│   └── check_envs.py            # 配置、模型及可选仿真检查
├── src/
│   ├── assets/robots/unitree_go2/
│   │   ├── go2_constants.py
│   │   └── xmls/               # 两个 XML 与完整 OBJ 网格
│   └── tasks/velocity/
│       ├── velocity_env_cfg.py
│       ├── mdp/                # 观测、奖励、命令、课程、终止条件
│       ├── rl/runner.py
│       └── config/go2/          # 注册、环境、PPO 配置
└── docs/
```

使用 Linux x86_64、Python 3.11、uv；GPU 仿真需要可访问的 NVIDIA GPU 和兼容驱动。
本项目锁定 PyTorch 2.7.1 CUDA 12.8 构建；CUDA 构建与驱动可见性是两项独立条件。
不需要激活或修改 Conda。以下命令均在项目根目录执行：

```bash
uv sync
uv run python -c "import mjlab; print('MJLab import OK')"
uv run python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
uv run python scripts/list_envs.py
uv run python scripts/train.py --help
uv run python scripts/play.py --help
uv run python scripts/train.py Unitree-Go2-Flat --help
uv run python scripts/check_envs.py
```

`uv sync` 创建项目 `.venv` 并以 editable 方式安装 `src`。`uv.lock` 应提交 Git；
`.venv`、缓存、构建产物及训练日志已忽略。打包配置显式包含 XML/OBJ，安装不依赖原始仓库。

实际扫描全部上游注册代码后，Go2 共有以下两个任务，无 Go2 motion tracking 任务。
Go2 模型预览入口也保留：`uv run python -m src.assets.robots.unitree_go2.go2_constants`（需要桌面显示）。

| 任务 | 用途 |
| --- | --- |
| `Unitree-Go2-Flat` | 平地速度跟踪 |
| `Unitree-Go2-Rough` | 崎岖地形速度跟踪，地形课程和高度扫描 |

训练：

```bash
uv run python scripts/train.py Unitree-Go2-Flat --agent.logger tensorboard
uv run python scripts/train.py Unitree-Go2-Rough --agent.logger tensorboard
```

GPU 小规模验收（只在 CLI 覆盖环境数与迭代数，不改变默认训练参数）：

```bash
uv run python scripts/check_envs.py --simulate --device cuda:0
uv run python scripts/train.py Unitree-Go2-Flat --env.scene.num-envs 8 --agent.max-iterations 2 --agent.run-name smoke_flat --agent.logger tensorboard
uv run python scripts/train.py Unitree-Go2-Rough --env.scene.num-envs 8 --agent.max-iterations 2 --agent.run-name smoke_rough --agent.logger tensorboard
```

Play：将下列路径替换为对应任务生成的 checkpoint（两个任务的观测维度不同，不能混用）。

```bash
uv run python scripts/play.py Unitree-Go2-Flat --checkpoint-file logs/rsl_rl/go2_velocity/<flat_run>/model_1.pt
uv run python scripts/play.py Unitree-Go2-Rough --checkpoint-file logs/rsl_rl/go2_velocity/<rough_run>/model_1.pt
```

可加 `--num-envs 1 --viewer native` 使用桌面 Viewer，或 `--viewer viser` 使用浏览器 Viewer。
不带 checkpoint 的预览使用 `--agent zero` 或 `--agent random`，例如：

```bash
uv run python scripts/play.py Unitree-Go2-Rough --agent zero --num-envs 1 --viewer viser
```

日志与断点续训：两个任务沿用上游实验名 `go2_velocity`，建议用 `--agent.run-name flat` / `rough` 区分。
上游默认日志后端为 WandB，本文训练命令显式使用 `--agent.logger tensorboard`，无需 WandB 登录；模型位于 `logs/rsl_rl/go2_velocity/<时间戳_运行名>/model_<迭代>.pt`，
配置快照位于同一目录的 `params/`。保留原始保存间隔 100 和训练结束保存机制，以及 Runner 保存时的 ONNX 导出。
ONNX 导出属于原始 checkpoint 流程，因此相应依赖仍保留，不包含实机部署代码。

```bash
uv run tensorboard --logdir logs/rsl_rl
uv run python scripts/train.py Unitree-Go2-Flat --agent.resume --agent.load-run '<flat_run>' --agent.load-checkpoint 'model_100.pt' --agent.logger tensorboard
uv run python scripts/train.py Unitree-Go2-Rough --agent.resume --agent.load-run '<rough_run>' --agent.load-checkpoint 'model_100.pt' --agent.logger tensorboard
```

扩展自己的四足或轮足机器人时，依次修改/新增：

1. `src/assets/robots/<robot>/xmls/`：MuJoCo XML 及网格；同时在 `pyproject.toml` 配置新资源的 package-data。
2. `src/assets/robots/<robot>/<robot>_constants.py`：参考 Go2 配置关节、执行器、初始状态、碰撞及物理参数。
3. `src/assets/robots/__init__.py`：导出机器人配置工厂。
4. `src/tasks/velocity/config/<robot>/env_cfgs.py`：参考 Go2 并复用 `make_velocity_env_cfg()`，匹配关节、body、site、传感器及动作/观测/奖励/终止条件。轮足需要按实际控制方式配置轮关节动作。
5. 同目录 `rl_cfg.py`：对应 PPO 配置和独立实验名。
6. 同目录 `__init__.py`：调用原始 `register_mjlab_task()` 注册训练和 Play 配置。父目录保留 `__init__.py`，由现有 `import_packages()` 自动发现。
7. 若任务名不采用 `Unitree-` 前缀，调整 `scripts/train.py`、`play.py`、`list_envs.py`、`check_envs.py` 中的 CLI 过滤条件；注册机制本身无需修改。

依赖说明：上游 `mjlab==1.2.0`、`mujoco-warp==3.5.0` 原样保留。
额外收紧 `mujoco==3.5.0`、`warp-lang==1.12.0`、`torch==2.7.1`，避免开放下限拉入未来核心版本；
RSL-RL 由 MJLab 精确约束为 5.0.1。TensorBoard 和列表脚本的 PrettyTable 显式声明。
PyTorch 使用官方 cu128 索引，其余包使用 PyPI；完整传递依赖由 `uv.lock` 固定。

常见问题：

- `nvidia-smi` 失败或 `torch.cuda.is_available()` 为 False：先检查驱动和容器 GPU 设备映射；更换 Python 包不能补出缺失的 GPU。
- Warp/仿真报 CUDA 错误：即使模型能由 CPU MuJoCo 编译，也不代表 MuJoCo Warp GPU 环境可运行；勿修改奖励或删除任务绕过。
- 无显示环境：Play 使用 `--viewer viser`；视频录制仍需要可用的 EGL/OpenGL 渲染环境。
- 下载失败：检查 PyPI、PyTorch 官方索引及 Python 下载站点网络连接，保留锁文件与版本约束重试。
- 本项目 CLI 仅显示 `Unitree-` 任务。MJLab 依赖包自身附带的内置机器人没有修改，不属于本项目复制的资产。
