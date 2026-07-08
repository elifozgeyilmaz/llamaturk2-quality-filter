#!/usr/bin/env bash
# =============================================================================
# setup_env.sh
# -----------------------------------------------------------------------------
# Create the Python virtual environment and install dependencies.
#
# RUN THIS ON THE TRUBA *LOGIN* NODE (it has internet).  Compute nodes do NOT,
# so they cannot pip-install — they just reuse the venv this script creates.
#
# Usage:
#     bash scripts/setup_env.sh
#
# After it finishes, SLURM jobs activate the venv with:
#     source <VENV_PATH>/bin/activate
# =============================================================================
set -euo pipefail

# ---- FILL THIS IN --------------------------------------------------------
# Where to create the venv. Put it somewhere persistent that compute nodes can
# read (your project dir or $HOME usually works; $SCRATCH may be purged).
VENV_PATH="${VENV_PATH:-$HOME/venvs/llamaturk2-qc}"
# -------------------------------------------------------------------------

# Load a Python module. Discover the exact name with:  module avail python
# Then replace the placeholder below.
# module load python/3.10   # <-- UNCOMMENT and set to a real module on TRUBA

echo "Creating venv at: $VENV_PATH"
python3 -m venv "$VENV_PATH"
source "$VENV_PATH/bin/activate"

python -m pip install --upgrade pip
python -m pip install -r "$(dirname "$0")/../requirements.txt"

echo
echo "Done. Virtual environment ready at: $VENV_PATH"
echo "SLURM scripts will activate it with:  source $VENV_PATH/bin/activate"
