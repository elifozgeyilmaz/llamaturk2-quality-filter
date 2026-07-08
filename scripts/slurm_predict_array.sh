#!/usr/bin/env bash
# =============================================================================
# slurm_predict_array.sh  —  SLURM ARRAY job: score MANY shards in parallel.
# -----------------------------------------------------------------------------
# Each array task scores ONE shard file. The list of shards is read from a text
# file (one path per line), e.g. shards.txt:
#
#     /path/to/corpus/fineweb_00.parquet
#     /path/to/corpus/fineweb_01.parquet
#     /path/to/corpus/hplt_00.jsonl.zst
#     ...
#
# Build that list with something like:
#     ls /path/to/corpus/*.parquet /path/to/corpus/*.jsonl.zst > shards.txt
#
# Then set the array range to match the number of lines. If shards.txt has 40
# lines, use --array=1-40. To score them 10-at-a-time, use --array=1-40%10.
#
# Submit with:
#     sbatch --array=1-40%10 scripts/slurm_predict_array.sh shards.txt fineweb
#   (2nd arg is the shard list; 3rd optional arg is the source name.)
# =============================================================================

# ---- SLURM SETTINGS: FILL THESE IN ------------------------------------------
# (same discovery commands as slurm_train.sh:
#   sacctmgr show assoc user=$USER format=account,partition,qos ; sinfo -s ;
#   module avail python ; echo $SCRATCH )
#
#SBATCH --job-name=qc-predict
#SBATCH --account=CHANGE_ME_ACCOUNT
#SBATCH --partition=CHANGE_ME_CPU_PARTITION
#SBATCH --qos=CHANGE_ME_QOS
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=logs/predict_%A_%a.out    # %A=array job id, %a=task id
#SBATCH --error=logs/predict_%A_%a.err
# NOTE: set the array range at submit time, e.g.  sbatch --array=1-40%10 ...
# -----------------------------------------------------------------------------

set -euo pipefail

# ---- PATHS: FILL THESE IN ---------------------------------------------------
PROJECT_DIR="${PROJECT_DIR:-$HOME/llamaturk2/turkish_quality_filter}"
VENV_PATH="${VENV_PATH:-$HOME/venvs/llamaturk2-qc}"
MODEL="models/quality_ft.bin"
OUTDIR="${OUTDIR:-preds}"                  # where prediction files go
KEEP_THRESHOLD="${KEEP_THRESHOLD:-0.5}"    # raise to be stricter
# -----------------------------------------------------------------------------

# Arguments: $1 = shard list file (required), $2 = source name (optional)
SHARD_LIST="${1:?Usage: sbatch --array=1-N scripts/slurm_predict_array.sh shards.txt [source]}"
SOURCE_NAME="${2:-unknown}"

# ---- ENVIRONMENT ------------------------------------------------------------
# module load python/3.10          # <-- UNCOMMENT: real module name
source "$VENV_PATH/bin/activate"
cd "$PROJECT_DIR"
mkdir -p logs "$OUTDIR"

# ---- pick THIS task's shard (line number = array task id) -------------------
SHARD_PATH="$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$SHARD_LIST")"
if [[ -z "$SHARD_PATH" ]]; then
    echo "No shard on line ${SLURM_ARRAY_TASK_ID} of ${SHARD_LIST} — nothing to do."
    exit 0
fi

# Build an output name from the shard's file name.
BASE="$(basename "$SHARD_PATH")"
OUT="${OUTDIR}/${BASE}.pred.jsonl"

echo "Array task ${SLURM_ARRAY_TASK_ID}: scoring ${SHARD_PATH}"
python -m src.predict_shard \
    --model "$MODEL" \
    --input "$SHARD_PATH" \
    --output "$OUT" \
    --source "$SOURCE_NAME" \
    --keep-threshold "$KEEP_THRESHOLD"

echo "Done -> $OUT"
