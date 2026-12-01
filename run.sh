#!/usr/bin/env bash
# Installs the solution in a virtual environment (.venv, created if missing) and runs it on the example scenes.
# Every option is passed to main.py (see README.md), e.g.:
#   ./run.sh                              all levels, all example scenes, no window
#   ./run.sh --levels 1 --scenes 0 3      scenes 0 and 3 of level 1
#   ./run.sh --levels 3 --render online   level 3 in the MuJoCo viewer
# The system packages of the machine prepared with part 1 are assumed (python3-venv, libegl1, libgl1; see
# docs/installation.md).
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
if [ ! -x .venv/bin/python ]; then
    echo "creating the virtual environment in .venv"
    "$PYTHON" -m venv .venv
fi
echo "installing the requirements"
.venv/bin/python -m pip install --quiet --disable-pip-version-check -r requirements.txt

exec .venv/bin/python main.py "$@"
