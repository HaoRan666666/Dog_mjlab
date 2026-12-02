<h1 align="center">Dog-mjlab</h1>

<p align="center"><strong>Vision-Based Quadrupedal Locomotion and Parkour</strong></p>

<p align="center">
  <a href="https://github.com/mujocolab/mjlab"><img alt="MJLab 1.4" src="https://img.shields.io/badge/MJLab-1.4-365f87"></a>
  <a href="https://github.com/google-deepmind/mujoco_warp"><img alt="MuJoCo Warp" src="https://img.shields.io/badge/Physics-MuJoCo%20Warp-365f87"></a>
  <a href="https://github.com/leggedrobotics/rsl_rl"><img alt="RSL-RL" src="https://img.shields.io/badge/RL-RSL--RL-365f87"></a>
</p>

<p align="center"><strong>English</strong> · <a href="README_CN.md">中文</a></p>

Dog-mjlab is a reinforcement learning research project for the **Unitree Go2** quadruped. It studies depth-guided locomotion over stairs and gaps in simulation, with camera-free PPO baselines for comparison. Visual stairs uses a CNN–GRU Actor trained with PPO. Visual gap crossing uses a separate recurrent depth policy distilled from a privileged parkour Teacher.

## Demonstrations

<table>
  <tr>
    <th width="50%">Visual stair climbing</th>
    <th width="50%">Blind stair climbing</th>
  </tr>
  <tr>
    <td align="center"><img src="assets/demos/gif/visual_stairs_20cm.gif" alt="Go2 climbs 20 cm steps with the policy depth image at upper left" width="420"><br>20 cm steps · 1.2 m/s forward command · <a href="assets/demos/mp4/go2_depth_stairs_20cm.mp4">Full MP4</a></td>
    <td align="center"><img src="assets/demos/gif/blind_stairs_15cm.gif" alt="Go2 climbs 15 cm steps using proprioception" width="420"><br>15 cm steps · 1.2 m/s forward command · <a href="assets/demos/mp4/go2_blind_stairs_15cm.mp4">Full MP4</a></td>
  </tr>
  <tr>
    <th>Visual Gap Student</th>
    <th>Stepping stones</th>
  </tr>
  <tr>
    <td align="center"><img src="assets/demos/gif/gap_student_l9_80cm.gif" alt="Visual Gap Student crossing six 80 cm gaps with the grayscale policy depth shown at upper right" width="420"><br>L9 · 80 cm gaps · 0.8 m/s forward command<br>6/6 gaps · 14.74 s · <a href="assets/demos/mp4/gap_student_l9_80cm.mp4">Full MP4</a></td>
    <td align="center"><img src="assets/demos/gif/stones_student_l4_20cm.gif" alt="Visual Stones Student crosses ten stepping stones with its grayscale depth input shown at upper right" width="420"><br>L4 · 20 cm stones · 0.5 m/s forward command<br>10/10 stones · 6.84 s · <a href="assets/demos/mp4/stones_student_l4_20cm.mp4">Full MP4</a></td>
  </tr>
</table>

## Highlights

- **Depth perception.** Raycast depth is projected to optical-axis depth, cropped and encoded by task-specific CNN–GRU networks. Visual stairs simulates image noise, camera mounting variation and observation delay. The Gap Student uses a fixed camera-frame delay.
- **Privileged-to-visual distillation.** An Extreme Parkour–inspired Teacher provides action labels on trajectories driven by the Student. Simulator waypoint directions supervise the Student's visual yaw predictions.
- **Terrain curricula and task rewards.** Rough terrain and stairs adapt difficulty to commanded travel and episode outcomes. Gap PPO uses waypoint velocity and heading tracking with body collision and foot-edge penalties. The Gap curriculum uses travel distance.

## Architecture

### Visual Stairs Actor

![Visual stairs Actor showing the two-frame CNN–GRU, proprioception input, joint actions and separate PPO Critic](assets/figures/visual-stairs-actor.svg)

The stairs camera crops a **27 × 48** raycast to **23 × 44** (height × width), applies simulated image noise and blur, and quantizes to uint8. The 50 Hz control loop appends frames to a seven-frame buffer and reads two frames at ages `[5, 0]` with a per-episode delay of zero or one control step. A shared CNN produces 256 features per frame. The GRU starts from zero for each pair and yields a 256-dimensional feature. The Actor combines it with 135 proprioceptive features for a 391-dimensional input and outputs 12 joint position actions. The PPO Critic receives a separate 777-dimensional observation. [Camera and export details](docs/depth_camera.md) · [Encoder implementation](src/tasks/velocity/rl/depth_encoder.py)

### Gap Teacher–Student Training

![Gap training from reward-driven PPO to online distillation on Student-driven rollouts](assets/figures/gap-teacher-student.svg)

Phase 1 trains the Gap Teacher with PPO and privileged simulator signals. Phase 2 freezes the Teacher and initializes the Student controller from it. During distillation the Teacher labels the states visited by the Student using real waypoint yaw, 132 terrain height samples (scandots), true body velocity and proprioceptive history. The Student replaces the encoded scandots with 32 visual terrain features. Its separate CNN–GRU takes one **58 × 87** float depth frame at 10 Hz with a one-frame delay. The recurrent state persists across visual updates until the environment resets. The network also predicts two relative waypoint yaw values.

The Student minimizes action L2 loss at each control step and yaw L2 loss at each fresh visual update. During training, the Actor uses detached visual yaw when the signed current-waypoint error is below 0.6 rad and otherwise uses simulated yaw. Playback uses visual yaw and, by default, true simulated body velocity. [Teacher reproduction](docs/extreme_parkour_deviations.md) · [Student training and evaluation](docs/extreme_parkour_gap_student.md)

## Supported Tasks

| Task | Entry point | Actor perception and learning |
| --- | --- | --- |
| Flat ground | `Unitree-Go2-Flat` | Proprioceptive velocity tracking with PPO |
| Rough terrain | `Unitree-Go2-Rough` | Proprioception and terrain height scan with PPO |
| Blind stairs | `Unitree-Go2-Stairs` | Proprioceptive velocity tracking with PPO |
| Visual stairs | `Unitree-Go2-Stairs-Depth` | Proprioception and depth CNN–GRU with PPO |
| Gap Teacher | `Unitree-Go2-Extreme-Parkour-Gap-Teacher` | Privileged observations and scandots with PPO |
| Gap Student | `scripts/extreme_parkour_gap_student/train.py` · `scripts/extreme_parkour_gap_student/play.py` | Depth CNN–GRU and online Teacher–Student distillation |
| Stones Teacher | `Unitree-Go2-Extreme-Parkour-Stones-Teacher` | Privileged observations and scandots with PPO |
| Stones Student | `scripts/train_extreme_parkour_stones_student.py` · `scripts/play_extreme_parkour_stones_student.py` | Depth CNN–GRU and online Teacher–Student distillation |

Registered task IDs use the shared train and play launchers. The visual Gap Student uses its own training, playback and evaluation scripts. Both Stones policies are available on `feat/extreme-parkour-stones-teacher`. The Stones evaluator reports per-stone visit rates and course success. [Task registration](src/tasks/velocity/config/go2/__init__.py) · [Gap Teacher registration](src/tasks/extreme_parkour/__init__.py)

## Experimental Results

| Setting | Simulation result |
| --- | --- |
| Visual stair climbing | Steps up to **25 cm** high |
| Visual gap crossing | Gaps up to **80 cm** wide |
| Visual stepping stones | **10/10 stones** in **6.84 s** |

The obstacle sizes are reported examples. The repository includes fixed-level gap evaluators and smoke-test records, with full success-rate benchmarks for these author-reported runs and hardware validation still undocumented. Gap evaluation records six-gap completion, consecutive gaps crossed and waypoint completion. The Student evaluator also reports landing stability. [Stair terrain preset](src/terrains/stairs.py) · [Gap geometry and metrics](docs/extreme_parkour_deviations.md) · [Student evaluation protocol](docs/extreme_parkour_gap_student.md#六沟壑评估)

## Pretrained Models

| Policy | Model types | Version | Download |
| --- | --- | --- | --- |
| Blind stairs PPO | Checkpoint, TorchScript, ONNX | `v1.0.0` | [Checkpoint](https://github.com/HaoRan666666/Dog_mjlab/releases/download/models-stairs-v1.0.0/stairs-v1.0.0-checkpoint.pt) · [TorchScript](https://github.com/HaoRan666666/Dog_mjlab/releases/download/models-stairs-v1.0.0/stairs-v1.0.0-torchscript.pt) · [ONNX](https://github.com/HaoRan666666/Dog_mjlab/releases/download/models-stairs-v1.0.0/stairs-v1.0.0-onnx.onnx) |
| Visual stairs PPO | Checkpoint | `v1.0.0` | [Checkpoint](https://github.com/HaoRan666666/Dog_mjlab/releases/download/models-stairs-depth-v1.0.0/stairs-depth-v1.0.0-checkpoint.pt) |
| Gap Teacher PPO | Checkpoint, TorchScript, ONNX | `v1.0.0` | [Checkpoint](https://github.com/HaoRan666666/Dog_mjlab/releases/download/models-gap-teacher-v1.0.0/gap-teacher-v1.0.0-checkpoint.pt) · [TorchScript](https://github.com/HaoRan666666/Dog_mjlab/releases/download/models-gap-teacher-v1.0.0/gap-teacher-v1.0.0-torchscript.pt) · [ONNX](https://github.com/HaoRan666666/Dog_mjlab/releases/download/models-gap-teacher-v1.0.0/gap-teacher-v1.0.0-onnx.onnx) |
| Visual Gap Student | Checkpoint | `v1.0.0` | [Checkpoint](https://github.com/HaoRan666666/Dog_mjlab/releases/download/models-gap-student-v1.0.0/gap-student-v1.0.0-checkpoint.pt) |

The initial archives remain in Git. New weights are distributed separately through Releases. See the [model index and maintenance guide](pretrained/README.md) and [GitHub Releases](https://github.com/HaoRan666666/Dog_mjlab/releases).

Stepping Stones Teacher uses the separate development branch. [Download v1.0.0 checkpoint](https://github.com/HaoRan666666/Dog_mjlab/releases/download/models-stones-teacher-v1.0.0/stones-teacher-v1.0.0-checkpoint.pt)

```bash
python scripts/download_models.py --list
python scripts/download_models.py --all
```

Play the archived checkpoints from the repository root.

```bash
./run_play.sh Unitree-Go2-Stairs \
  --checkpoint-file pretrained/go2_stairs/2026-11-18_model_29999/model_29999.pt \
  --num-envs 1 --viewer viser --no-export

./run_play.sh Unitree-Go2-Stairs-Depth \
  --checkpoint-file pretrained/go2_stairs_depth/2026-11-21_model_28000/model_28000.pt \
  --num-envs 1 --viewer viser --no-export --show-depth-images

./run_play.sh Unitree-Go2-Extreme-Parkour-Gap-Teacher \
  --checkpoint-file pretrained/go2_extreme_parkour_gap_teacher/2026-11-23_model_15000/model_15000.pt \
  --viewer viser --terrain-level 9 --no-export

./scripts/run_python.sh scripts/extreme_parkour_gap_student/play.py \
  --checkpoint-file pretrained/go2_extreme_parkour_gap_student/2026-12-01_model_15000/model_15000.pt \
  --viewer viser --terrain-level 9 --show-depth-images
```

## Quick Start

Use Linux, Python 3.11 and `uv`. GPU training uses an NVIDIA driver compatible with the locked CUDA 12.8 PyTorch wheels. CPU is available for short checks.

```bash
git clone https://github.com/HaoRan666666/Dog_mjlab.git
cd Dog_mjlab
uv sync --locked
./scripts/run_python.sh scripts/list_envs.py
```

The launchers use the repository's `.venv`.

## Training & Play

### Training

```bash
./run_train.sh Unitree-Go2-Stairs-Depth \
  --env.scene.num-envs 16 --agent.run-name stairs_depth

./run_train.sh Unitree-Go2-Extreme-Parkour-Gap-Teacher \
  --env.scene.num-envs 128 --env.sim.nconmax 48 --agent.run-name gap_teacher

# Download the pinned Teacher before distillation.
python scripts/download_models.py --model gap-teacher --version v1.0.0

./scripts/run_python.sh scripts/extreme_parkour_gap_student/train.py \
  --teacher-checkpoint pretrained/go2_extreme_parkour_gap_teacher/2026-11-23_model_15000/model_15000.pt \
  --num-envs 128 --nconmax 48
```

Use `./run_train.sh <task-id>` with the registered IDs for the velocity-tracking baselines. The environment counts above are configurable. Runs are saved under `logs/rsl_rl/`. [Terrain curricula](docs/terrain_curriculum.md) · [Student continuation and metrics](docs/extreme_parkour_gap_student.md)

### Playback and Monitoring

Set `STAIRS_DEPTH_CKPT` to a checkpoint from your visual-stairs run.

```bash
./run_play.sh Unitree-Go2-Stairs-Depth \
  --checkpoint-file "$STAIRS_DEPTH_CKPT" --num-envs 1 --viewer viser \
  --no-export --show-depth-images --show-depth-rays

./scripts/run_python.sh -m tensorboard.main --logdir logs/rsl_rl
```

Open the address shown by Viser, typically `http://localhost:8080`. The shared player exports trained policies when `--no-export` is omitted. Gap Student playback has its own viewer and checkpoint loader. PPO runs log to TensorBoard, while Student training writes `metrics.jsonl`. [Depth visualization and export](docs/depth_camera.md)

## Repository Structure

```text
Dog_mjlab/
├── assets/                        # README figures and demonstration media
│   ├── demos/
│   └── figures/
├── docs/                          # Technical notes and third-party licenses
├── pretrained/                    # Model index, provenance and local downloads
├── scripts/                       # Shared entry points and task-specific CLIs
│   ├── extreme_parkour_gap_student/
│   └── extreme_parkour_gap_teacher/
├── src/
│   ├── assets/                    # Go2 robot model and meshes
│   ├── parkour_student/           # Visual policy, environment and distillation
│   ├── perception/                # Raycast depth sensing and preprocessing
│   ├── playback/                  # Visualization and manual control
│   ├── tasks/
│   │   ├── extreme_parkour/        # Gap Teacher environment and PPO
│   │   └── velocity/              # Go2 velocity tasks and visual stairs Actor
│   └── terrains/                  # Terrain generators
├── tests/                         # Gap Teacher and Student regression tests
├── run_train.sh
└── run_play.sh
```

## Acknowledgements

- The Go2 task lineage starts with [Unitree RL MJLab](https://github.com/unitreerobotics/unitree_rl_mjlab). The simulation and RL stack uses [MJLab](https://github.com/mujocolab/mjlab), [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) and [RSL-RL](https://github.com/leggedrobotics/rsl_rl).
- The depth camera, depth preprocessing, and visual-stairs encoder adapt components from RoboParty's P-BFM. [P-BFM source](https://github.com/Roboparty/P-BFM)
- The stair camera geometry was informed by [PROOF](https://syw-robotics.github.io/proof-loco/).
- The gap terrain and two-phase training adapt the released [Extreme Parkour implementation](https://github.com/chengxuxin/extreme-parkour).

The repository includes the [Apache 2.0 license](LICENCE). Adapted depth components and Extreme Parkour material retains its **CC BY-NC 4.0** terms and attribution. The noncommercial restriction applies to that material. [Depth components notice and license](docs/third_party/Depth-Components-NOTICE.md) · [Extreme Parkour license](docs/third_party/Extreme-Parkour-LICENSE.txt)
