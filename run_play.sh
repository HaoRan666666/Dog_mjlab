#!/usr/bin/env bash
# Forward the existing play.py CLI unchanged.
set -euo pipefail
exec "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/scripts/run_python.sh" scripts/play.py "$@"
