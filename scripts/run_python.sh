#!/usr/bin/env bash
# Process-local environment for the uv-managed project interpreter.
# Execute this script; do not source it into an Isaac Lab or ROS shell.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  printf '%s\n' 'Error: execute scripts/run_python.sh; do not source it.' >&2
  return 1
fi
set -euo pipefail

# Remove inherited Python/toolchain/loader overrides before invoking Python.
# Driver visibility, NCCL, display and MuJoCo backend settings are preserved.
unset VIRTUAL_ENV VIRTUAL_ENV_PROMPT UV_PROJECT_ENVIRONMENT
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL
unset CUDA_HOME CUDA_PATH LIBRARY_PATH LD_LIBRARY_PATH LD_PRELOAD LD_AUDIT
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/local/nvidia/bin

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
PROJECT_VENV="$PROJECT_ROOT/.venv"
PROJECT_PYTHON="$PROJECT_VENV/bin/python"
cd -- "$PROJECT_ROOT"

if [[ ! -f "$PROJECT_VENV/pyvenv.cfg" || ! -x "$PROJECT_PYTHON" ]]; then
  printf 'Error: project virtual environment is missing or broken: %s\nRun uv sync --locked in the project root first (see README).\n' "$PROJECT_VENV" >&2
  exit 1
fi

# Bootstrap with stdlib only: importing torch before setting the loader path can
# already fail. sysconfig handles Python versions and lib/lib64 layouts.
if ! PROJECT_LIBRARIES="$("$PROJECT_PYTHON" -I - "$PROJECT_VENV" <<'PY'
import pathlib
import sys
import sysconfig

venv = pathlib.Path(sys.argv[1]).resolve()
if pathlib.Path(sys.prefix).resolve() != venv:
    sys.exit(f"Error: interpreter does not belong to project .venv: {sys.prefix}")
sites = list(dict.fromkeys(pathlib.Path(sysconfig.get_path(key))
                          for key in ("purelib", "platlib")))
torch_lib = next((site / "torch/lib" for site in sites
                  if (site / "torch/lib").is_dir()), None)
if torch_lib is None:
    sys.exit("Error: PyTorch is missing from project .venv; run uv sync --locked.")
nvrtc_lib = next((site / "nvidia/cuda_nvrtc/lib" for site in sites
                  if (site / "nvidia/cuda_nvrtc/lib").is_dir()), None)
if (torch_lib / "libtorch_cuda.so").is_file():
    if not (torch_lib / "libtorch_cuda_linalg.so").is_file():
        sys.exit("Error: libtorch_cuda_linalg.so is missing; repair .venv with uv sync --locked --reinstall-package torch.")
    if (nvrtc_lib is None or not list(nvrtc_lib.glob("libnvrtc.so*"))
            or not list(nvrtc_lib.glob("libnvrtc-builtins.so*"))):
        sys.exit("Error: CUDA NVRTC libraries are missing from .venv; repair dependencies with uv sync --locked --reinstall.")
libraries = [torch_lib]
if nvrtc_lib is not None:
    libraries.append(nvrtc_lib)
for site in sites:
    libraries.extend(sorted(path for path in (site / "nvidia").glob("*/lib")
                            if path.is_dir()))
# Standard NVIDIA container driver mounts; system ldconfig paths also apply.
libraries.extend(path for path in map(pathlib.Path, (
    "/usr/local/nvidia/lib", "/usr/local/nvidia/lib64")) if path.is_dir())
print(":".join(str(path) for path in dict.fromkeys(libraries)))
PY
)"; then
  printf '%s\n' 'Error: project environment check failed; see the error above and README installation instructions.' >&2
  exit 1
fi

export VIRTUAL_ENV="$PROJECT_VENV"
export UV_PROJECT_ENVIRONMENT="$PROJECT_VENV"
export PATH="$PROJECT_VENV/bin:$PATH"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PROJECT_ROOT"
# Never append the inherited Isaac/ROS/CUDA library paths. An explicit opt-in
# extension supports unusual driver/NCCL installations without global changes.
export LD_LIBRARY_PATH="$PROJECT_LIBRARIES"
if [[ -n "${DOG_MJLAB_EXTRA_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$DOG_MJLAB_EXTRA_LIBRARY_PATH"
fi

# Accept former script paths used by existing run commands.
if (($#)); then
  script_path=${1#"$PROJECT_ROOT"/}
  case "${script_path#./}" in
    scripts/extreme_parkour_gap_student/train.py) script_path=scripts/extreme_parkour/gap/train_student.py ;;
    scripts/extreme_parkour_gap_student/play.py) script_path=scripts/extreme_parkour/gap/play_student.py ;;
    scripts/extreme_parkour_gap_student/eval.py) script_path=scripts/extreme_parkour/gap/eval_student.py ;;
    scripts/extreme_parkour_gap_teacher/eval.py) script_path=scripts/extreme_parkour/gap/eval_teacher.py ;;
    scripts/train_extreme_parkour_stones_student.py) script_path=scripts/extreme_parkour/stones/train_student.py ;;
    scripts/play_extreme_parkour_stones_student.py) script_path=scripts/extreme_parkour/stones/play_student.py ;;
    scripts/eval_extreme_parkour_stones_teacher.py) script_path=scripts/extreme_parkour/stones/eval_teacher.py ;;
    scripts/stones_ablation.py) script_path=scripts/extreme_parkour/stones/ablation.py ;;
    scripts/download_models.py) script_path=scripts/models/download.py ;;
    scripts/publish_model.py) script_path=scripts/models/publish.py ;;
    scripts/list_envs.py) script_path=scripts/tools/list_envs.py ;;
    scripts/visualize_terrain.py) script_path=scripts/tools/visualize_terrain.py ;;
    *) script_path=$1 ;;
  esac
  shift
  set -- "$script_path" "$@"
fi

# No uv sync/run here: use the installed environment without network or installs.
exec "$PROJECT_PYTHON" "$@"
