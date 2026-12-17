#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NVCC="${NVCC:-$(command -v nvcc || true)}"

if [[ -z "$NVCC" ]]; then
  echo "[ERROR] nvcc not found. Install CUDA Toolkit 12.x and add nvcc to PATH." >&2
  exit 1
fi

echo "[BUILD] NVCC : $NVCC"
echo "[BUILD] OUT  : $REPO_DIR/p100_kernels.so"

"$NVCC" -gencode arch=compute_60,code=sm_60 -O3 --use_fast_math \
  -Xcompiler -fPIC -shared --cudart=shared \
  -o "$REPO_DIR/p100_kernels.so" \
  "$REPO_DIR/src/p100_kernels.cu"

echo "[OK] Built $REPO_DIR/p100_kernels.so"
