#!/usr/bin/env bash
# =============================================================================
# slurm_train.sh  —  ONE CPU job that prepares data, trains, and evaluates.
# -----------------------------------------------------------------------------
# Submit with:   sbatch scripts/slurm_train.sh
#
# fastText trains on CPU in seconds-to-minutes, so no GPU is requested.
# =============================================================================

# ---- SLURM SETTINGS: FILL THESE IN ------------------------------------------
# Discover the right values on TRUBA with:
#   sacctmgr show assoc user=$USER format=account,partition,qos   # account / qos
#   sinfo -s                                                      # partitions
#   module avail python                                           # python module
#   echo $SCRATCH                                                 # scratch path
#
#SBATCH --job-name=qc-train
#SBATCH --account=CHANGE_ME_ACCOUNT        # <-- your account
#SBATCH --partition=CHANGE_ME_CPU_PARTITION # <-- a CPU partition
#SBATCH --qos=CHANGE_ME_QOS                 # <-- your QOS (or delete this line)
#SBATCH --time=00:30:00                     # <-- walltime HH:MM:SS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4                   # <-- match fasttext.thread in train.yaml
#SBATCH --mem=8G                            # <-- memory
#SBATCH --output=logs/train_%j.out         # stdout (logs/ must exist)
#SBATCH --error=logs/train_%j.err
# -----------------------------------------------------------------------------

set -euo pipefail

# ---- PATHS: FILL THESE IN ---------------------------------------------------
PROJECT_DIR="${PROJECT_DIR:-$HOME/llamaturk2/turkish_quality_filter}"  # <-- project location
VENV_PATH="${VENV_PATH:-$HOME/venvs/llamaturk2-qc}"                    # <-- from setup_env.sh
CONFIG="configs/train.yaml"
# -----------------------------------------------------------------------------

# ---- ENVIRONMENT ------------------------------------------------------------
# module load python/3.10          # <-- UNCOMMENT: real module name (module avail python)
source "$VENV_PATH/bin/activate"

cd "$PROJECT_DIR"
mkdir -p logs models data/ft

echo "== Step 1/3: convert labeled JSONL to fastText format =="
python -m src.prepare_fasttext \
    --input  data/labeled.jsonl \
    --outdir data/ft \
    --valid-ratio 0.1 \
    --seed 42

echo "== Step 2/3: train fastText model =="
python -m src.train --config "$CONFIG"

echo "== Step 3/3: evaluate (keep-precision, reject-recall, confusion matrix) =="
python -m src.evaluate --config "$CONFIG"

echo "Done."
