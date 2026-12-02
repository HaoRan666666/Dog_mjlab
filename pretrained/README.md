# 预训练模型

[manifest.json](manifest.json) 记录每个任务的固定默认版本、历史版本、训练来源、附件、本地路径、字节数和 SHA256。已发布版本记录 [GitHub Releases](https://github.com/HaoRan666666/Dog_mjlab/releases) 的附件地址。首批归档仍由 Git 跟踪。此后新生成或下载的权重由 `.gitignore` 忽略。

- Training checkpoint 保留完整训练状态，用于播放、PPO 续训和 Teacher–Student 蒸馏。
- TorchScript 和 ONNX 是推理导出文件。已归档的导出由发布流程按原字节保存。
- 训练配置、归档说明和 Git 状态快照随代码维护。训练日志和中间权重留在 `logs/`。

## 下载和校验

在仓库根目录使用 Python 3.11 或更新版本。下载器使用标准库并读取系统代理环境变量，如 `HTTPS_PROXY`。

```bash
python scripts/models/download.py --list
python scripts/models/download.py --model stairs-depth
python scripts/models/download.py --model gap-teacher
python scripts/models/download.py --model gap-student --version v1.0.0
python scripts/models/download.py --all
```

`--all` 选取各任务已固定的默认版本。梅花桩 Teacher 的默认版本为 `v1.0.0`（15000 轮），可用 `--model stones-teacher` 单独下载。梅花桩 Student 可使用训练日志或本地归档 `pretrained/go2_extreme_parkour_stones_student/2026-12-02_model_15000_depth_noise/`中的 checkpoint。

已有文件校验通过时会跳过。若路径已存在但 SHA256 不同，请先自行备份或移走文件再重试。也可以离线校验已有归档。

```bash
python scripts/models/download.py --all --verify-local
python scripts/models/download.py --model gap-teacher --version v1.0.0 --verify-local
```

播放和蒸馏命令见 [README](../README_CN.md#预训练模型)。恢复已归档的 PPO 训练时，可显式指定 checkpoint。训练参数应与该次实验相匹配。

```bash
./run_train.sh Unitree-Go2-Stairs \
  --resume-checkpoint-file pretrained/go2_stairs/2026-11-18_model_29999/model_29999.pt \
  --agent.run-name stairs_resume
```

从 `pretrained/` 播放并重新导出时，新导出写入 `logs/exports/<任务目录>/<版本或归档目录>/`。Gap Student 继续使用专用播放和续训入口，并在续训时校验原始 Teacher 的 SHA256。

## 发布新版本

在本地或训练服务器安装 GitHub CLI 及 Python 3.11 或更新版本。用 `gh auth login` 或工具支持的 `GH_TOKEN` 环境变量认证。凭据需要目标仓库的 Contents 写权限，签发的 Release 面向公开下载。先备份源文件并核对发布计划。

```bash
bash scripts/models/publish.sh --model gap-student --version v1.1.0 \
  --checkpoint /path/to/model_15000.pt --iteration 15000 --dry-run
```

确认后去掉 `--dry-run`。可添加 `--torchscript`、`--onnx`、一个或多个 `--config`、`--training-date YYYY-MM-DD`、`--training-commit SHA`、`--compatible-commit SHA`、`--results '实验结果及条件'` 和 `--notes path/to/notes.md`。无法追溯的训练信息留空，发布说明会显示为未知。用 `--set-default` 更新任务的固定默认版本。新版本下载到任务目录下独立的版本子目录。

发布脚本检查远端版本和标签，创建草稿、上传选中的附件并逐个下载计算 SHA256，通过后正式发布。正式发布后的公开下载也通过 SHA256 校验时，才写入索引。若草稿附件已上传齐全，使用原参数加 `--resume-draft` 继续校验和发布。若正式发布后公开校验或索引写入失败，使用原参数加 `--verify-existing` 重新校验并补写索引。使用新版本号发布更改。脚本操作见 [GitHub CLI 手册](https://cli.github.com/manual/gh_release_create)。

发布后审阅索引和中英文 README，把已验证的 Release 链接加入模型表。提交时选择索引和文档，新增权重通过 Release 分发。
