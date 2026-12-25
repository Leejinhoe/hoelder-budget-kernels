#!/bin/bash
# Builds the kernels and two Python environments.  Start it from the top folder: bash vllm_plugin/setup.sh
#   envs/vl  vLLM 0.35.0 with the HB plugin, for default vLLM, its batch-invariant mode and HB
#   envs/bx  BitExact LLM with vLLM 0.32.0, only with BITEXACT=1
set -e; cd "$(dirname "$0")/.."; T=$PWD; NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
[ -d cutlass ] || bash setup.sh
A=$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100 && echo 80 || echo 89)      # tested on the A100 (sm_80) and the L4 (sm_89)
N="$NVCC -O3 --fmad=false -std=c++17 -shared -Xcompiler -fPIC -arch=sm_$A -DSTG=2"
cd vllm_plugin; $N -o pag_$A.so hb_paged.cu; $N -o mod_$A.so hb_model_wide.cu; $N -I ../cutlass/include -o lin_$A.so hb_linear_wide.cu; cd "$T"
pip install -q uv
uv venv -q envs/vl --python 3.12; uv pip install -q --python envs/vl/bin/python vllm==0.35.0 datasets ./vllm_plugin
envs/vl/bin/python vllm_plugin/patch_tile_table.py; envs/vl/bin/python vllm_plugin/prompts.py Qwen/Qwen3-1.7B Qwen/Qwen3-4B
if [ "$BITEXACT" = 1 ]; then
  uv venv -q envs/bx --python 3.12; uv pip install -q --python envs/bx/bin/python "bitexact[cuda,vllm] @ git+https://github.com/mynotwo/bitexact-llm.git" datasets
  envs/bx/bin/python -c "from huggingface_hub import snapshot_download as d; d('unsloth/Llama-3.2-1B',allow_patterns=['*.safetensors','*.json'])"
  PATH=$T/envs/bx/bin:$PATH envs/bx/bin/python vllm_plugin/bitexact_model.py unsloth/Llama-3.2-1B "$T/out/bitexact_llama"
fi
