#!/usr/bin/env bash
set -euo pipefail

LELAB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON="${LELAB_PYTHON:-$LELAB_ROOT/../.venv/bin/python}"
export LELAB_BIMANUAL_HOME="${LELAB_BIMANUAL_HOME:-$HOME/.local/share/lelab-bimanual}"
exec "$PYTHON" "$LELAB_ROOT/run_bimanual.py" "$@"
