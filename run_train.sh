#!/usr/bin/env bash
# Forward the existing train.py CLI unchanged.
set -euo pipefail
exec "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/scripts/run_python.sh" scripts/train.py "$@"
