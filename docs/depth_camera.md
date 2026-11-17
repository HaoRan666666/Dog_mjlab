# Go2 深度观测

`Unitree-Go2-Stairs-Depth` 自动启用深度相机，将深度历史经逐帧共享 CNN 接入 Actor。Critic 保留原观测，训练继续使用 RSL-RL PPO，不使用 GRU。原 Flat、Rough、Stairs 任务继续使用无相机的原生环境。

## 代码组织

| 文件 | 职责 |
| --- | --- |
| `src/perception/depth_camera.py` | 保留 P-BFM 原文件名及完整实现：内参、光学射线、安装随机化、传感器配置工厂 |
| `src/perception/instinct_direct_depth.py` | 保留 P-BFM 原文件名及实现：深度转换、预处理、历史和延迟 |
| `src/perception/depth_observation.py` | MJLab 初始化、reset/step 后更新深度及输出观测 |
| `src/perception/environment.py` | 为视觉任务选择适配环境，其余任务使用原生环境 |
| `src/tasks/velocity/config/go2/stairs_depth.py` | Go2 相机安装参数、视觉任务及 PPO 配置 |
| `src/tasks/velocity/rl/depth_encoder.py` | 逐帧共享 CNN 及 RSL-RL Actor 接口 |

不再保留早期独立相机分支、单独的 `depth_processing.py` / `depth_history.py` 或 `depth_runtime/` 子目录。旧 `--enable-depth-camera`、`--depth-camera.*` 参数和 `env.depth_camera` 接口已移除；使用独立视觉任务开启相机。历史阶段的测试结果保留在 [早期报告](reports/DEPTH_CAMERA_MIGRATION_REPORT.md)，不代表这些旧接口仍可使用。

## 使用命令

在项目根目录执行：

```bash
uv run python scripts/train.py Unitree-Go2-Stairs-Depth \
  --env.scene.num-envs 16 --agent.max-iterations 2 --agent.run-name stairs_depth

uv run python scripts/play.py Unitree-Go2-Stairs-Depth \
  --checkpoint-file 'logs/rsl_rl/go2_stairs_depth/<run>/model_1.pt' \
  --num-envs 1 --viewer viser --no-export
```

Play 可加 `--gamepad` 控制速度命令。旧无视觉 checkpoint 使用原 `Unitree-Go2-Stairs` 播放，不可直接加载到视觉任务。此次文件整理没有改变现有 `stairs_depth` 网络结构或参数键。

相机参数由 `stairs_depth.py` 中的 `go2_depth_config()` 指定，训练配置保存在 `params/env.yaml` 的 `pb_depth` 字段。Play 使用任务配置；checkpoint 不自动恢复相机参数，修改配置后须保证训练与播放一致。

## 实时深度图

播放时添加 `--show-depth-images`，在 Viser 页面展开 **Depth images**：

```bash
# 使用已有无视觉楼梯策略行走，同时观察深度图
uv run python scripts/play.py Unitree-Go2-Stairs \
  --checkpoint-file pretrained/go2_stairs/2026-11-16_model_29999/model_29999.pt \
  --num-envs 1 --viewer viser --no-export --show-depth-images

# 无模型时检查相机；零动作仅用于预览
uv run python scripts/play.py Unitree-Go2-Stairs-Depth \
  --agent zero --num-envs 1 --viewer viser --show-depth-images
```

面板显示完整 64×36 光学 Z 深度图、处理后的当前 18×32 图像，以及 8 帧历史中的选定帧。灰度固定为 0 米黑、2.5 米白，无效命中也映射白色；绿色边框标记裁剪区域。图像按最近邻放大，显示刷新约 10 Hz，感知与控制频率不变。

历史滑块 `0` 为最旧、`7` 为最新；面板同时显示当前环境、延迟与名义帧龄。reset 后历史由首帧填充。可暂停、单步或切换环境对照；勾选 `Show images` 控制显示，添加 `--show-depth-rays` 可同时显示三维扫描线。

原 Flat/Rough/Stairs 任务开启显示时会自动附加相机，但仍加载原任务的策略与观测组，**图像不会输入无视觉模型**；此时面板显示 Camera history。深度任务显示 Actor history，直接读取返回给策略的缓存图像。图像面板只读，不推进传感器、历史或随机状态；仅支持 `--viewer viser` / `auto`。

## 第三视角检查扫描范围

无需 checkpoint，直接使用零动作查看安装和扫描几何：

```bash
uv run python scripts/play.py Unitree-Go2-Stairs-Depth \
  --agent zero --num-envs 1 --viewer viser --show-depth-rays
```

打开终端显示的网址（默认 `http://localhost:8080`）。可先点击 `Pause`，再点击 `Reset Environment`，从侧面和上方旋转观察；需要观察运动过程时恢复播放。零动作仅用于检查，不能代表训练后的行走策略。播放已有视觉 checkpoint 时，在原 Play 命令后添加 `--show-depth-rays` 即可。

- 蓝色线框：完整64×36图像的边界像素射线，延伸到光学Z=2.5米的远平面。
- 绿色线框：裁剪后Actor保留的18×32区域，对应图像下半部的中间区域。
- 细射线和圆点：每4像素抽样并补充边界，蓝色为裁掉的区域，绿色为保留区域。圆点表示量程内的实际交点。
- 红色射线：没有在有效光学深度范围内命中；橙色圆点是相机射线起点。

线框是视野范围示意，会延伸到障碍物后方；判断是否穿透应看细射线的终点和命中圆点。只抽样**显示**，实际感知仍计算全部2304条射线。显示当前所选环境的即时扫描，Actor输入历史可能延迟一个控制步。

在 `Depth scan → Show scan` 中开关显示；`Controls → Scene → Debug Viz → Enabled` 也须保持开启。默认启用显示调试，不必修改任务配置。`--show-depth-rays` 支持 Go2 任务和 Viser，原无视觉任务会自动附加仅用于查看的相机；`--viewer auto` 配合该开关会选择 Viser。

实现位于 `src/playback/depth_scan.py`，读取P-BFM安装随机化后实际送入MuJoCo-Warp的世界射线，未修改上游感知代码、相机参数或PPO。检查时重点看橙色起点是否在机头、视野是否朝前下方、交点是否落在地面/台阶表面，以及绿色区域是否覆盖希望Actor看到的台阶。

## 图像与历史

- Go2 安装：`base_link`，位置 `(0.34, 0, 0.04)` 米，下俯 30°；感知组 `(0,)`，排除父刚体。未修改机器人动力学或物理碰撞规则。
- 原图：64×36，水平 FOV 89.51°、垂直 FOV 58.29°，射线距离转光学 Z 深度。
- 处理：使用 P-BFM `optical_z_maxcrop18_reset_v2`，无效深度映射为最远 2.5 米；上裁18行、左右各裁16列，3×3 Gaussian 模糊、归一化和 uint8 量化。
- 历史：37 帧缓存，采样年龄 `[35,30,25,20,15,10,5,0]`，旧到新；每回合随机0/1控制步延迟。对应环境 reset 时用新帧填满历史。
- 安装随机化：每回合位置±1厘米，camera_link坐标系 RPY ±[2,10,2]°。当前 profile 不使用额外图像噪声。
- Actor 图像观测：`obs["depth_image"]` 为 uint8 `[N,8,18,32]`；编码器转float/255，逐帧输出256维后拼接2048维，与原135维本体观测融合。Critic仍为777维。

环境在官方最终 forward/sense 后读出深度，不添加物理步；返回观测持有独立副本，后续部分 reset 不会改写已返回样本。

## 来源与许可

两个感知模块来自 [RoboParty/P-BFM](https://github.com/Roboparty/P-BFM/tree/2aa985ac50162e446532d1e7231f81902c221e49)，固定提交 `2aa985ac50162e446532d1e7231f81902c221e49`。除增加来源/许可说明及将 `pbfm.perception.depth_camera` 改为相对导入外，保留源文件实现。许可为 **CC BY-NC 4.0**，见 [完整许可证](third_party/P-BFM-LICENSE.txt)。Go2 配置及 MJLab 环境连接在源文件外完成。

没有复制 RealSense 硬件采集、G1 状态同步或深度到地形网格的模块。CNN 位于任务的 RL 目录；保留 P-BFM 逐帧共享结构，按用户要求不使用其 GRU。PPO 适配不等于完整复现 P-BFM 训练算法。具体差异和验证边界见 [视觉移植报告](reports/PBFM_DEPTH_REPRODUCTION_REPORT.md)。
