#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

SITE_PACKAGES="$PWD/.venv/lib/python3.11/site-packages"

export LD_LIBRARY_PATH="$SITE_PACKAGES/torch/lib:$SITE_PACKAGES/nvidia/cuda_nvrtc/lib"

exec uv run --no-sync python scripts/train.py "$@"
