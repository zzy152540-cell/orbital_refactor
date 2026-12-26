#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${PYTHON_EXE:-}" ]]; then
  python_executable="$PYTHON_EXE"
elif [[ -x "$project_root/.venv/bin/python" ]]; then
  python_executable="$project_root/.venv/bin/python"
else
  python_executable=python3
fi

cd "$project_root"
exec "$python_executable" "$project_root/run_party_a_fixed.py"
