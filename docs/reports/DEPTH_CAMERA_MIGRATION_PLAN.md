# 深度相机接入方案（MJLab 1.4.0）

## 基线与范围

2026-11-16，起点提交 a45df50，工作区干净。实际导入 `.venv/lib/python3.11/site-packages/mjlab`，非 editable MJLab。uv.lock 与运行时均为 MJLab 1.4.0；MuJoCo/MuJoCo-Warp 3.8.1、Warp 1.12.0、Torch 2.7.1+cu128、RSL-RL 5.2.0、Viser 1.1.1。不更改依赖、机器人 XML、控制、奖励、终止、课程、策略观测或网络。

GPU 为 RTX 4070 Laptop 8 GiB；检查时已有用户训练占用 4284 MiB，总占用 5234 MiB、利用率 84%。保留该进程，先做 CPU 正确性验证，再根据剩余显存逐级测试 GPU；并发训练下性能只作参考。

## 源码结论

- 检查原生 ManagerBasedRlEnv、Scene、SensorContext、RayCastSensor 与 train/play、Go2 配置。官方 reset/step 已在最终状态上 forward/sense，update(dt) 只使 Sensor.data 缓存失效，不执行射线检测；禁止用 update 代替 sense。
- RayCastSensor 的 distances 是米制沿射线距离，未命中为 -1；frame_quat_w 为 wxyz。原生针孔模板使用边缘采样、单 fovy、-Z，故新增像素中心、独立 fx/fy、+Z 光学模板，仍交给原生 RayCastSensor 执行。
- 参考本地 P-BFM 提交 2aa985ac50162e446532d1e7231f81902c221e49 的 depth_camera、depth_preprocessing、instinct_direct_depth、envs/mjlab/config/core、depth_contract.json、TRAINING.md。借鉴光学坐标、有效权重降采样、reset 填满历史的方法；不接入其 RL 框架、37 帧 uint8 合约、裁剪或安装噪声。改编模块明确保留 CC BY-NC 4.0 来源声明及许可证副本。

## 接入设计

1. `src/perception` 提供配置/射线模板、处理、历史及环境工厂。`enable_depth_camera=False` 时直接创建原生环境；开启时追加一个 Scene sensor 并使用小型子类在 super.reset/step 后读出数据。初始化只 forward/sense，不额外执行 reset 或改变 episode。自动 reset 用 done mask 填满对应历史；手动部分 reset 不推进其他环境历史。
2. Go2 body `base_link`：+X 前、+Y 左、+Z 上。安装平移 (0.34, 0, 0.04) m，位于前部碰撞壳之外；光轴下俯 25°，光学 X 右/Y 下/Z 前。固定安装，无 XML 变动。默认检测 geom group 0（现有地形），排除机器人 group 2/3，保留可配置过滤及 exclude_parent_body。
3. 默认 64×36，HFOV 89°、VFOV 58°，Z 范围 0.1–2.5 m。为覆盖画角边缘 2.5 m Z 平面，射线最大距离取 2.5/min(ray_z)，而非直接限制为 2.5 m 欧氏距离。无效 Z 置最大值且 mask=False；原始距离保留 -1 哨兵。每控制步更新一次，不修改 actor/critic 字典。
4. 原始范围、米制 Z 和有效 mask 为原生分辨率；归一化/网络单帧/可选历史使用处理后的分辨率。预处理裁剪、降采样、噪声、失效、尺度默认关闭；历史默认关闭，开启后 oldest→newest，容量 delay+(T-1)*skip+1。
5. train/play 增加独立开关和相机配置；调试脚本支持 headless PNG、统计、内外参、性能测量。不开启在线 Viser 图像插件，先验证现有 Viewer 不受影响。

## 验证及风险

先验证数学方向、平面 Z、无效值、历史延迟和部分 reset，再验证 Flat/Stairs/Rough 图片、CPU/GPU 多环境、原 checkpoint/短 PPO/Viser。分离 sense、处理、PNG I/O 开销，报告 GPU 同时训练的干扰；不将 smoke test 当收敛验证。原观测维度预期 Flat 47/74、Rough 234/261、Stairs 135/777，动作12，dt .005、decimation4。

射线过滤不是物理碰撞过滤，不改变实际碰撞参数。自定义障碍物需放入检测组；include_geom_groups 若包含机器人组可能自遮挡。安装朝向必须通过实际几何射线测试核验。遵循前一条明确删除请求删除两个旧 tests 文件，保留旧报告的历史结果但移除失效执行指令。
