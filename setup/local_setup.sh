#!/usr/bin/env bash
# Set up a local Linux PC (or WSL2 on Windows) with an NVIDIA GPU.
#
#   export MINDEYE_LORA_ROOT=~/mindeye2_lora            # the workspace (fast local disk)
#   export MINDEYE_LORA_CACHE=~/.cache/mindeye_lora     # model weights, big downloads
#   bash setup/local_setup.sh
#
# Install PyTorch with CUDA for your GPU FIRST (https://pytorch.org/get-started/locally/);
# like the Colab script, this one never touches torch. Then everything else is the same
# as on Colab. Copy your Google Drive workspace here with setup/drive_sync.sh pull.
set -euo pipefail

: "${MINDEYE_LORA_ROOT:?set MINDEYE_LORA_ROOT to your workspace folder first}"
export MINDEYE_LORA_CACHE="${MINDEYE_LORA_CACHE:-$HOME/.cache/mindeye_lora}"
mkdir -p "${MINDEYE_LORA_ROOT}" "${MINDEYE_LORA_CACHE}"
echo "→ workspace: ${MINDEYE_LORA_ROOT}"
echo "→ caches:    ${MINDEYE_LORA_CACHE}"

if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "✗ nvidia-smi not found: no NVIDIA driver visible. Install the driver first."
  exit 1
fi

python - <<'PY'
import sys
try:
    import torch
except ImportError:
    sys.exit("✗ PyTorch is not installed. Install it with CUDA from "
             "https://pytorch.org/get-started/locally/ , then rerun this script.")
if not torch.cuda.is_available():
    sys.exit(f"✗ PyTorch {torch.__version__} cannot see the GPU (CPU-only build?). "
             "Reinstall the CUDA build from https://pytorch.org/get-started/locally/")
p = torch.cuda.get_device_properties(0)
print(f"✔ torch {torch.__version__}, GPU {p.name}, {p.total_memory / 1e9:.1f} GB")
if p.total_memory < 14e9:
    print("  ! under ~15 GB of GPU memory: training needs ~8 GB, decoding ~10 GB; "
          "a 12 GB card should work, smaller ones may not")
PY

cd "$(dirname "$0")/.."
# Packages Colab ships preinstalled. Those that depend on torch go in with --no-deps so
# your CUDA build of torch is never replaced; their other imports are filled in by the
# self-healing import check at the end of colab_setup.sh.
python -m pip install -q "transformers>=4.40" "safetensors>=0.4" "pandas" "scikit-image>=0.22" \
  "omegaconf>=2.3" "pillow" "requests" "packaging" "importlib_metadata" "regex" "ftfy"
python -m pip install -q --no-deps "diffusers>=0.27" "pytorch-lightning>=2.1" "torchmetrics" \
  "lightning-utilities" "timm>=0.9"
python -c "import torchvision" 2>/dev/null || {
  echo "✗ torchvision missing: install it together with torch from pytorch.org"; exit 1; }
bash setup/colab_setup.sh      # the rest of the installs are the same everywhere
echo "✔ local setup done. Each new shell: export MINDEYE_LORA_ROOT and MINDEYE_LORA_CACHE again."
