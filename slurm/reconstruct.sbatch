#!/bin/bash
#SBATCH --job-name=earthrover-reconstruct
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=at6461@nyu.edu

# ── CloudBurst SCRATCH layout ─────────────────────────────────────────────────
# Assumes you cloned the repo to: $SCRATCH/nyu-earthrover/
# Conda env "rover_env_gpu" created by setup_cluster.sh
# HDF5 log at: $SCRATCH/nyu-earthrover/logs/run.h5
# ─────────────────────────────────────────────────────────────────────────────

REPO="$SCRATCH/nyu-earthrover"
CONDA_ENV="rover_env_gpu"
OUTPUT_DIR="$REPO/output"
LOG_FILE="$REPO/logs/run.h5"

echo "=== earthrover-reconstruct  $(date) ==="
echo "Node:    $(hostname)"
echo "SCRATCH: $SCRATCH"
echo "GPU:     $(nvidia-smi --query-gpu=name --format=csv,noheader)"

# ── Activate conda env ────────────────────────────────────────────────────────
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

# ── Run reconstruction pipeline ───────────────────────────────────────────────
cd "$REPO"

python reconstruct.py \
    --log            "$LOG_FILE" \
    --target-frame-idx 400 \
    --output-dir     "$OUTPUT_DIR" \
    --dpvo-ckpt      "REPOS/DPVO/dpvo.pth" \
    --da3-ckpt       "depth-anything/DA3-Metric-Large" \
    --sam3-ckpt      "REPOS/sam3/checkpoints/sam3_large.pt" \
    --device         cuda \
    --keyframe-stride 5

echo ""
echo "=== Done $(date) ==="
echo "Outputs:"
ls -lh "$OUTPUT_DIR/"
ls -lh "$OUTPUT_DIR/slam_output/" 2>/dev/null || true
