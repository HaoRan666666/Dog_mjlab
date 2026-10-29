# 迁移记录与验证

来源：本地 `/home/xhr/开源项目/unitree_rl_mjlab`，commit `1425b15f73bd4095f0df53709d7c389c3eb9e790`。
复制前 `git status --short` 为空。只读取来源，未修改上游、Conda、其他项目或全局 Python。
本目录原先仅有环境提供的只读 `.git/.agents/.codex` 空目录，无项目文件。

## 引用审计与精简

扫描上游全部 `task_id=`、Go2 引用及 Train/Play 导入后，确认仅有 `Unitree-Go2-Flat` 和 `Unitree-Go2-Rough`。
`TerrainType = Literal["rough", "obstacles"]` 是未使用的类型声明，不是额外注册 Demo。
追踪任务均属 G1 / G1-23Dof，没有 Go2 motion 任务。

保留依赖链：任务注册 → Go2 env/rl 配置 → 公共 velocity_env_cfg、velocity/mdp、velocity/rl →
Go2 constants → go2.xml + OBJ 网格；同时保留 scene_go2.xml 和 constants 自带模型预览入口。
公共 MDP 中部分功能来自 `mjlab.envs.mdp` / `mjlab.tasks.velocity.mdp`，继续依赖固定版本的 MJLab。

| 删除项 | 原因 |
| --- | --- |
| deploy/、simulate/ | SDK/DDS/硬件与部署仿真，无 Go2 训练调用 |
| unitree_a2/as2/g1/h1_2/h2/r1 模型与对应 velocity 配置 | 其他机器人专属；同步清理 robots 导出 |
| src/tasks/tracking/、src/assets/motions/ | 仅 G1 与 G1-23Dof 使用；入口 motion 分支一并删除 |
| scripts/csv_to_npz.py | G1 motion 转换，无 Go2 引用 |
| scripts/visualize_terrain.py | 独立示例仅支持 Go1/G1/Yam，未被 Go2 调用；训练所需地形及 Viewer 保留 |
| doc/、旧 README、setup.py | 删除无关文档，重写说明；用单一 pyproject.toml 替换打包配置 |

## 代码与依赖变更

- `src/assets/robots/__init__.py` 只导出 Go2；其余保留的 src 文件与上游逐字节相同，SHA-256 见 source-manifest.json。
- Train/Play 保持原始环境构建、GPU 选择、多 GPU、PPO、视频和 checkpoint 流程，仅删除已移除的 motion 分支。
- Play 原实现引用未定义的 `cfg.wandb_run_path`、`cfg.registry_name`。删除无用远程分支，缺少本地 checkpoint 时返回明确 ValueError。
- Train/Play 顶层开启 help；列表和 CLI 筛选 `Unitree-`，避免把依赖 MJLab 附带任务混入项目菜单。
- 原始 VelocityOnPolicyRunner 连同保存时 ONNX 导出完整保留，wandb/onnxscript 并非纯部署依赖。
- 新增 `scripts/check_envs.py`，枚举所有本地任务，检查 train/play 配置及模型，可选创建环境并执行一步；不更改正式训练配置。
- setuptools 发现全部 `src.*`，显式打包 XML/OBJ；原始 setup.py 只列 `src` 的问题已修正。
- Python 使用上游安装文档建议的 3.11。核心依赖保留 `mjlab==1.2.0`、`mujoco-warp==3.5.0`。
- MJLab 1.2.0 官方元数据要求 `torch>=2.7.0`、`warp-lang>=1.12.0`、`mujoco>=3.5.0`、`rsl-rl-lib==5.0.1`。
  初次无附加限制解析到 torch 2.15、MuJoCo 3.17，未安装；收紧到 torch 2.7.1+cu128、MuJoCo 3.5.0、Warp 1.12.0 后重新锁定，未放宽上游约束。
- `.gitignore` 排除环境、日志和构建产物，不排除 uv.lock。此执行环境的 `.git` 为只读空目录，未执行 Git 提交。

## 实测结果

验证正在进行；以下最终结果将在安装结束后补充。
