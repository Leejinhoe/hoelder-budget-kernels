#!/usr/bin/env bash
# Python packages and the CUTLASS headers (BSD-3-Clause, NVIDIA).  Needs a CUDA toolkit with nvcc and a CUDA build of PyTorch.
set -e
cd "$(dirname "$0")"
python3 -m pip install -q -r requirements.txt
CUTLASS=39443ce4b67bcb651a17430afbd3e7285097d352
if [ ! -d cutlass/include ]; then
  git init -q cutlass
  git -C cutlass fetch -q --depth 1 https://github.com/NVIDIA/cutlass "$CUTLASS"
  git -C cutlass checkout -q FETCH_HEAD
fi
mkdir -p out
for m in 1.7B 4B; do cp -n "results/L4_v8/cache_$m.npz" "out/cache_${m}_L4.npz" 2>/dev/null || true; done   # read by experiments/t12, t13, t27
echo "ready: python verify.py"
