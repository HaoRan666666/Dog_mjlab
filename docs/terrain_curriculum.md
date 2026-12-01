# 速度自适应地形课程

`terrain_levels_vel` 使用本回合的实际出生位置计算平面净位移。期望距离为每个控制步的 `norm(command[:2]) × step_dt` 之和，包含结束步，支持回合中切换速度。纯旋转指令的期望平面距离为零。

- 升级：正常超时结束、没有失败终止，且净位移严格大于 `clip(期望距离 × 0.8, 1.5, 4.0)` 米。
- 降级：失败终止（包括跌倒），或移动回合的净位移严格小于期望距离的 50%。失败优先，不能同时升级。
- 其余保持。整个回合没有平移指令时，不按距离升降级；跌倒仍降级。
- 初始化和未结束回合的手动重置不触发等级调整。

门槛参数在课程项的 `params` 中可覆盖：`promotion_ratio`、`promotion_distance_range`、`demotion_ratio`。8 秒恒定直行指令为 0.2、0.4、0.6、0.8 m/s 时，对应门槛为 1.5、2.56、3.84、4.0 m。

`TerrainProgress` 作为 metrics 项在每步结束、指令重采样之前积分，并在出生随机化之后清零和记录起点。起点直接读取自由关节 `qpos`，避免重置后尚未刷新 `xpos` 的问题。它与 `terrain_levels_vel` 配套使用；修改来自共享速度任务配置，因此 Rough 和 Stairs 的地形课程均生效，Flat 仍无地形课程。

原有 `Curriculum/terrain_levels` 日志名称保留；新增 `Episode_Metrics/commanded_planar_speed` 记录回合平均指令平面速度。暂不记录上台阶成功率，也不依据爬出阶梯区域升级。净位移仍会使转弯回合吃亏。

验证改动效果时，应对比同一组固定台阶高度、速度、种子和回合数下的新旧策略。固定高度可通过将对应子地形的 `step_height_range` 设为 `(h, h)` 实现，并移除 `terrain_levels` 课程项以关闭升降级。训练等级上升本身不能证明爬阶能力提高；本次代码验证不包含重新训练和策略效果对比。

此前课程回归测试已执行通过；测试文件现已按用户要求删除。

## 固定高度楼梯播放

`--stair-height 0.20` 为播放生成一座上行楼梯，每级 20 cm。地形沿用训练预设的 30 cm 踏面、1.5 m 顶平台和 8 × 8 m 地形块。Go2 在坡底朝上坡出生，每次重置回到同一起点。

```bash
./run_play.sh Unitree-Go2-Stairs \
  --checkpoint-file pretrained/go2_stairs/2026-11-18_model_29999/model_29999.pt \
  --num-envs 1 --viewer viser --no-export --stair-height 0.20 \
  --gamepad --gamepad-device /dev/input/js0
```

视觉模型使用 `Unitree-Go2-Stairs-Depth` 和对应 checkpoint。添加 `--show-depth-images` 可在 Viser 查看策略读取的深度图。
