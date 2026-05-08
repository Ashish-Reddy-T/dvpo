#!/bin/bash
# ============================================================================
# NYU CloudBurst cluster environment setup for nyu-earthrover.
#
# Run ONCE on a compute node with GPU access (srun or interactive OOD terminal):
#   bash slurm/setup_cluster.sh
#
# What this does:
#   1. Creates conda env "rover_env_gpu" with Python 3.10
#   2. Installs PyTorch (CUDA 12.1) + all pip deps
#   3. Installs editable repos: DA3, SAM3
#   4. Builds DPVO CUDA extensions (requires GPU on the build node)
#   5. Downloads DA3-METRIC-LARGE weights via HuggingFace Hub
#
# Prerequisites on CloudBurst:
#   - module load cuda/12.1  (or whichever CUDA 12.x is available)
#   - conda is available (NYU Greene has it via 'module load miniconda3')
#   - Repo already cloned to $SCRATCH/nyu-earthrover/
# ============================================================================

set -e   # exit on first error

REPO="$SCRATCH/nyu-earthrover"
ENV="rover_env_gpu"

echo "============================================================"
echo "  NYU CloudBurst setup for nyu-earthrover"
echo "  Repo:  $REPO"
echo "  Env:   $ENV"
echo "  Date:  $(date)"
echo "============================================================"

# ── Validate we are in the right place ───────────────────────────────────────
if [ ! -f "$REPO/reconstruct.py" ]; then
    echo "ERROR: $REPO/reconstruct.py not found."
    echo "Clone the repo first: git clone <your-repo-url> $REPO"
    exit 1
fi

cd "$REPO"

# ── Check CUDA is accessible ─────────────────────────────────────────────────
if ! command -v nvcc &>/dev/null; then
    echo "WARNING: nvcc not in PATH — DPVO CUDA build will fail."
    echo "Run 'module load cuda/12.1' (or check available modules with 'module avail cuda')."
fi
echo "CUDA: $(nvcc --version 2>/dev/null | head -1 || echo 'nvcc not found')"
echo "GPU:  $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'no GPU')"

# ── Create / update conda env ─────────────────────────────────────────────────
if conda env list | grep -q "^${ENV} "; then
    echo "Conda env '$ENV' already exists — skipping creation."
else
    echo ""
    echo "[1/5] Creating conda env '$ENV' with Python 3.10 …"
    conda create -y -n "$ENV" python=3.10
fi

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$ENV"

# ── PyTorch (CUDA 12.1) ───────────────────────────────────────────────────────
echo ""
echo "[2/5] Installing PyTorch with CUDA 12.1 …"
pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu121 \
    --quiet

# ── Core pip packages ─────────────────────────────────────────────────────────
echo ""
echo "[3/5] Installing pip packages …"
pip install \
    h5py pillow numpy scipy \
    open3d networkx \
    open_clip_torch \
    transformers \
    lpips \
    pytorch-mppi \
    opentelemetry-sdk opentelemetry-exporter-otlp \
    pyyaml aiohttp requests \
    huggingface_hub \
    einops imageio omegaconf \
    trimesh plyfile safetensors \
    opencv-python-headless \
    --quiet

# xformers for DA3 (CUDA wheels available on Linux)
pip install xformers --index-url https://download.pytorch.org/whl/cu121 --quiet || \
    echo "WARNING: xformers install failed (non-fatal — DA3 will fall back to standard attention)"

# ── Editable repo installs ────────────────────────────────────────────────────
echo ""
echo "[4/5] Installing editable repos (DA3, SAM3, ConceptGraphs) …"

# Depth Anything 3
if [ -d "REPOS/Depth-Anything-3" ]; then
    pip install -e REPOS/Depth-Anything-3 --no-deps --quiet
    echo "  DA3 installed."
else
    echo "  WARNING: REPOS/Depth-Anything-3 not found — skip."
fi

# SAM 3
if [ -d "REPOS/sam3" ]; then
    pip install -e REPOS/sam3 --quiet
    echo "  SAM3 installed."
else
    echo "  WARNING: REPOS/sam3 not found — skip."
fi

# ── Build DPVO CUDA extensions ────────────────────────────────────────────────
echo ""
echo "[5/5] Building DPVO CUDA extensions …"
if [ -d "REPOS/DPVO" ]; then
    # Enable loop closure before build
    sed -i 's/LOOP_CLOSURE: False/LOOP_CLOSURE: True/' REPOS/DPVO/dpvo/config.py 2>/dev/null || true
    pip install -e REPOS/DPVO --quiet
    echo "  DPVO built."
else
    echo "  WARNING: REPOS/DPVO not found — skip DPVO build."
fi

# ── Download model weights ────────────────────────────────────────────────────
echo ""
echo "[Weights] Downloading DA3-METRIC-LARGE via HuggingFace Hub …"
python - << 'PYEOF'
from huggingface_hub import snapshot_download
import os
cache = os.path.join(os.environ.get("SCRATCH", "."), "hf_cache")
path = snapshot_download(
    "depth-anything/DA3-Metric-Large",
    cache_dir=cache,
    ignore_patterns=["*.md"],
)
print(f"  DA3-METRIC-LARGE weights at: {path}")
PYEOF

echo ""
echo "============================================================"
echo "  Setup complete!  Activate with: conda activate $ENV"
echo "  Submit job:  sbatch slurm/reconstruct.sbatch"
echo "============================================================"
