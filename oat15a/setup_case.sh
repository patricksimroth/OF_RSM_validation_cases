#!/bin/bash
# Assemble a ready-to-run OAT15A case, see meshing/setup_case.py (--help).
if [ -z "${WM_PROJECT_DIR:-}" ]; then
    source /usr/lib/openfoam/openfoam2512/etc/bashrc
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$(cd "${SCRIPT_DIR}/../.." && pwd)/.venv/bin/python3" "${SCRIPT_DIR}/meshing/setup_case.py" "$@"
