#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ -v PATHLENS_PYTHON ]]; then
    exec "$PATHLENS_PYTHON" "$root/reproduce.py" "$@"
fi
exec python3 "$root/reproduce.py" "$@"
