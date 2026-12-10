#!/usr/bin/env bash
# Submit from the directory containing train_scene_classifier.py:
# sbatch --partition=YOUR_YSU_PARTITION --export=ALL submit_scene_classifier.sbatch
# Supply cluster-specific GPU type/account/constraint as sbatch CLI options.
# Export PYTHON_BIN, DATASET_ROOT, MANIFEST_PATH and RUN_DIR first.
# Re-submit with the same RUN_DIR to resume last.pt after each <=8h allocation.
#SBATCH --job-name=accident-scene-b0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --signal=USR1@240
#SBATCH --output=scene-classifier-%j.log

set -euo pipefail
: "${PYTHON_BIN:?Export the cluster GPU environment Python executable}"
: "${DATASET_ROOT:?Export directory containing original ACCIDENT MP4 files}"
: "${MANIFEST_PATH:?Export prepared scene-classifier manifest JSON}"
: "${RUN_DIR:?Export persistent checkpoint/output directory}"
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:?}}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$RUN_DIR"

args=(
  --manifest "$MANIFEST_PATH" --dataset-root "$DATASET_ROOT" --output "$RUN_DIR"
  --device cuda:0 --resume auto --epochs "${EPOCHS:-20}"
  --batch-size "${BATCH_SIZE:-16}" --frames-per-window 4 --image-size 224
  --workers "${LOADER_WORKERS:-2}" --threads 2 --amp bf16
  --initial-weights "${WEIGHTS_PATH:-imagenet}"
  --session-seconds "${SESSION_SECONDS:-28800}" --stop-margin-seconds 240
  --checkpoint-every-steps 50 --log-every-steps 10
)
if [[ "${ALLOW_WEIGHT_DOWNLOAD:-0}" == 1 ]]; then
  args+=(--allow-weight-download)
fi
if [[ "${ALLOW_LEGACY_PTS_POLICY:-0}" == 1 ]]; then
  args+=(--allow-legacy-pts-policy)
fi
# The Slurm warning signal reaches this step; Python saves and exits cleanly.
srun --mpi=none --ntasks=1 --unbuffered "$PYTHON_BIN" "$REPO_DIR/run_on_h100.py" "$REPO_DIR/train_scene_classifier.py" "${args[@]}"
