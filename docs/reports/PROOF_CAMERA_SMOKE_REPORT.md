# PROOF 参考相机规格验证

本次按用户指定的 [PROOF 参考规格](https://syw-robotics.github.io/proof-loco/) 调整分辨率、FOV、裁剪和历史帧，保留原有 RP1 噪声、0～2.5 m 归一化、相机安装随机化、奖励、地形及 RSL-RL PPO。不是对 PROOF 完整训练算法的复现。

## 输入与网络

尺寸均为 H×W。

| 项目 | 修改前 | 修改后 |
| --- | --- | --- |
| 原始深度 | 36×64 | 27×48 |
| 水平/垂直 FOV | 89.51° / 58.29° | 87° / 58° |
| 裁剪（上/下/左/右） | 18/0/16/16 | 2/2/2/2 |
| 处理图 | 18×32 | 23×44 |
| 历史输出 | 8 帧 | 2 帧 |
| 采样年龄（控制步） | [35,30,25,20,15,10,5,0] | [5,0] |
| 环形缓存 | 37 帧 | 7 帧 |
| Actor 深度特征 | 2048 | 512 |
| Actor MLP 输入 | 2183 | 647 |
| Critic 输入 | 777 | 777 |

采样间隔仍为5个控制步（100 ms），每回合仍随机延迟0或1步。缓存最小容量为 `(2-1)×5+1+1=7`，reset 使用首帧填满。CNN 保留原卷积、2×4池化和256维单帧投影；池化分区适配新特征图12×22，并与 PyTorch 自适应平均池化的数值及梯度对照。

训练、Play、观测空间和导出元数据读取同一相机配置；Actor 从观测推导帧数及图像大小。Viser 标签与滑块随配置生成，索引0为旧帧、1为新帧。

## 冒烟结果

- 5项单元测试通过：裁剪/无效像素、缓存容量、两种延迟下多次环形回绕及部分reset、池化数值/梯度、编码器归一化/时间顺序/反向传播/TorchScript。
- RTX 4070 Laptop GPU（8 GiB），16环境，2次PPO更新，每次24步，共768个环境步。保持5个学习epoch、4个mini-batch及原训练参数。
- Actor观测 `[16,135]`，Critic `[16,777]`，深度 `uint8 [16,2,23,44]`，缓存 `[16,7,23,44]`，编码输出 `[16,512]`。
- 两次value loss约0.02281、0.00769；全部损失和Actor参数有限。17组Actor参数发生更新，包含CNN。成功保存 `model_1.pt`。
- 使用新视觉checkpoint和已有无视觉checkpoint各运行12步Viser播放，均自动退出。验证真实GUI面板、0/1历史索引、切换环境、只读显示、部分reset、自动timeout及三维射线；未进行浏览器截图外观评估。
- Play生成TorchScript、ONNX及`depth_contract.json`。ONNX checker通过；通过ONNX ReferenceEvaluator执行推理，与在线策略和TorchScript对照，`rtol=2e-4, atol=2e-5`内一致。
- ONNX沿用固定batch=1：`obs [1,135]`、`depth_image [1,2,23,44]`，输出`actions [1,12]`。TorchScript的双环境推理亦通过。外部深度输入为归一化float32。

## 显存

| 测量项 | 结果 |
| --- | --- |
| PyTorch训练前已分配 | 18.39 MiB |
| PPO训练阶段PyTorch峰值已分配 | 235.17 MiB |
| PPO训练阶段PyTorch峰值保留 | 270 MiB |
| 训练完成时nvidia-smi进程显存采样 | 528 MiB |
| 单环境uint8环形深度缓存 | 21,312 → 7,084 bytes（减少约66.8%） |
| 单环境单份深度观测 | 4,608 → 2,024 bytes（减少约56.1%） |

PyTorch统计不包含全部Warp、MuJoCo和CUDA上下文内存；528 MiB是进程采样值而非峰值。缓存缩减为张量大小计算，没有对旧配置重新做整进程显存基准；不能将缓存缩减比例直接当作总显存缩减比例。

## 复现与产物

```bash
uv run python -m unittest discover -s tests -p 'test_depth_contract.py' -v
uv run python scripts/train.py Unitree-Go2-Stairs-Depth \
  --env.scene.num-envs 16 --agent.max-iterations 2 --agent.run-name proof_camera_smoke
uv run python scripts/play.py Unitree-Go2-Stairs-Depth \
  --checkpoint-file 'logs/rsl_rl/go2_stairs_depth/<run>/model_1.pt' \
  --num-envs 1 --viewer viser --show-depth-images --show-depth-rays
```

本次产物位于 `logs/rsl_rl/go2_stairs_depth/proof_camera_smoke_verified/`，包含checkpoint、配置快照、TensorBoard日志、`smoke_metrics.json`、`play_smoke_metrics.json`、`exported/`以及实际使用的验证脚本和控制台日志。该目录被Git忽略。普通Play命令持续运行，Ctrl+C退出；本次验证脚本限制12步并自动停止。

旧8帧视觉checkpoint的Actor输入层不兼容，需要重新训练；无视觉checkpoint仍使用原任务播放。上述结果验证接口和短时训练可运行，不证明长期收敛或爬阶成功率。
