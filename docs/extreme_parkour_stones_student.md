# 梅花桩视觉 Student

从仓库根目录启动。Teacher 负责生成动作标签，Student 控制环境并学习动作和视觉航向。复用 Gap 的深度预处理、延迟帧、GRU、历史编码与在线蒸馏损失。默认使用模拟器真速度，播放时可用 `--use-estimator` 单独检验速度估计器。

## 训练

以下示例用 32 个环境、每轮 120 个控制步训练 5000 轮，每 100 轮保存一次。Teacher 路径可换成经过验证的其他梅花桩 Teacher。默认地形为五级课程，每级一列。可用 `--depth-noise` 启用深度噪声，继续训练和播放时会沿用对应 checkpoint 的相机配置。

```bash
TEACHER=logs/rsl_rl/go2_extreme_parkour_stones_teacher/2026-11-30_19-49-02_stones10_total_clip/model_2000.pt
RUN=logs/rsl_rl/go2_extreme_parkour_stones_student/$(date +%Y-%m-%d_%H-%M-%S)
./scripts/run_python.sh scripts/extreme_parkour/stones/train_student.py \
  --teacher-checkpoint "$TEACHER" --device cuda:0 --num-envs 32 \
  --steps-per-env 120 --iterations 5000 --save-interval 100 --log-dir "$RUN"
```

每轮的动作和航向损失保存在 `$RUN/metrics.jsonl`。续训时使用同一 Teacher 和蒸馏配置，指定 `--resume`、更大的总迭代数和新的输出目录。

## 播放和评估

```bash
STUDENT="$RUN/model_5000.pt"
./scripts/run_python.sh scripts/extreme_parkour/stones/play_student.py \
  --checkpoint-file "$STUDENT" --device cpu --viewer viser --show-depth-images \
  --terrain-level 4 --speed 0.5
./scripts/run_python.sh scripts/extreme_parkour/stones/eval_teacher.py --student \
  --checkpoint-file "$STUDENT" --device cpu --terrain-level 4 --speed 0.5 \
  --episodes 32 --output "$RUN/eval_L4.json"
```

评估使用独立的 Student 视觉控制器，统计每桩访问率、成功率、桩区速度和终点表现。L0 到 L4 的桩面边长依次为 32、29、26、23、20 cm。
