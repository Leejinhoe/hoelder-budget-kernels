# Hölder-Budget Kernels

Code, constants and measurement logs for the paper
**"Hölder-Budget Kernels: Fast LLM Inference with Identical Bits Across GPU Generations"** (Jinhoe Lee, preprint, December 2026).

The same model with the same input returns the same bits for any batch, input length, tile shape and GPU generation we tested.
Before each matrix product the input vectors are scaled onto an integer grid, so that by Hölder's inequality no partial sum
exceeds 2^24. Every FP32 addition inside the product is then exact, and the order of addition has no effect.

## Results on A100, H100 and RTX PRO 6000

Qwen3-8B and 14B inside vLLM 0.35.0 give the same bits on three GPU generations (SHA-256, first 16 digits; logs in
`results/bits_8B_14B`):

| Model | Output | A100 | H100 | RTX PRO 6000 (Blackwell) |
|---|---|---|---|---|
| 8B | 8,192 sampled tokens | `267d04bb5a91ea38` | same | same |
| 8B | their log-probabilities | `8457a093db4bb7b4` | same | same |
| 8B | 64 requests × 512 tokens | `a35a70cc1850b802` | same | same |
| 14B | 8,192 sampled tokens | `667c2b3c19f24697` | same | same |
| 14B | their log-probabilities | `3e2398134f3c037f` | same | same |
| 14B | 64 requests × 512 tokens | `5b570f4adc475cf7` | same | same |

Time inside vLLM, default vLLM on the same GPU = 1:

| GPU | Models | Prompt, up to 4,096 tokens | Next token | Prompt and 256 tokens |
|---|---|---|---|---|
| H100 | 8B, 14B | 1.07–1.14 | 1.01–1.06 | 1.04–1.12 |
| A100 | 1.7B, 4B | 0.93–1.16 | 1.03–1.15 | 1.02–1.11 |

Every time is in [`results/vllm_inside_H100/tables.md`](results/vllm_inside_H100/tables.md) and
[`results/vllm_inside/tables.md`](results/vllm_inside/tables.md). The H100 runs used kernels written for the Hopper
generation, [`hb_linear_90.cu`](vllm_plugin/hb_linear_90.cu) and [`hb_attention_90.cu`](vllm_plugin/hb_attention_90.cu). How to run
them, and how to check the bits of 8B and 14B, is in [`vllm_plugin/README.md`](vllm_plugin/README.md).

## Check it yourself

You need an NVIDIA GPU (Turing or newer; the paper used a T4, an A100 and an L4), a CUDA toolkit with `nvcc`, and a CUDA build
of PyTorch. A Google Colab GPU runtime has all of them. The paper used PyTorch 2.14.1 and CUDA 13.0.

```bash
bash setup.sh                  # Python packages and the CUTLASS headers (pinned commit)
python verify.py               # Qwen3-1.7B, about 3 minutes on a T4
python verify.py --model 4B
```

`verify.py` downloads the unchanged Qwen3 weights from Hugging Face and runs two checks:

1. SHA-256 of all logits for 1×128, 1×2,048 and 4×1,024 WikiText-2 tokens against Table 1 of the paper.
2. The log-probabilities of 8,192 tokens that were generated on an L4 are computed again on your GPU with a KV cache and
   compared with the values recorded on the L4.

Expected hashes (first 16 digits, `expected.json`):

| Model | 1×128 | 1×2,048 | 4×1,024 | Generation |
|---|---|---|---|---|
| Qwen3-1.7B | `83d4cfb24c72fccb` | `bda275670eb6d1a7` | `3e57215f23051518` | `f4377be93bf9fc12` |
| Qwen3-4B | `3ae8c1429e3c6ed3` | `9c706edf17b18dd6` | `1558f3fb389bc442` | `81696b6108c5e68b` |

Both models also pass on an H100 (`results/H100/verify_1.7B_4B.log`).

A new GPU generation may not satisfy Assumptions 1 and 3 of the paper (exact tensor-core accumulation, and the same values of
`rsqrtf` and `expf`). `experiments/t1_layer.py` and `experiments/x1_funcs.py` test them.

## Contents

| Path | What it is |
|---|---|
| `kernels/hb_attention.cu` | attention for whole prompts (Theorems 1–3) |
| `kernels/hb_attention_fast.cu` | the same with fewer instructions, used on the A100 |
| `kernels/hb_decode.cu`, `hb_decode_split.h` | attention with a KV cache |
| `kernels/hb_linear_wide.cu`, `hb_linear_few.h` | linear layers on tensor cores (Theorem 4), with CUTLASS tiles |
| `kernels/hb_model_wide.cu`, `hb_wide.h` | integer conversion and the simpler linear kernel used on the T4 |
| `kernels/hb_fused.cu` | normalisation, RoPE and SiLU fused with the conversion to integers |
| `kernels/hb_model.cu`, `hb_linear_cutlass.cu` | the earlier kernels with groups of 128 (Table 6) |
| `constants/` | balancing constants of Qwen3-1.7B, 4B, 8B and 14B, one file per model, the same on every GPU |
| `apple_gpu/` | Metal version of the same specification (Apple M1, prompts only) |
| `vllm_plugin/` | the kernels as a plugin for vLLM 0.35.0, with the kernels for the H100 and the scripts that compare it with default and batch-invariant vLLM; see its [README](vllm_plugin/README.md) |
| `experiments/` | the measurement scripts as they were run; start them from the top folder, e.g. `MODEL=Qwen3-1.7B python experiments/t12_cross.py` |
| `results/` | logs and arrays of the measurements, by GPU; `results/vllm_inside*` were measured inside vLLM, `results/bits_8B_14B` compares 8B and 14B on three GPUs |

The scripts in `experiments/` are research code. Only their paths were changed for this repository. Some of them read files that
earlier scripts wrote to `out/`, and the vLLM scripts need vLLM 0.35.0 in its own environment (see `experiments/run_A100_vllm.py`).

### Apple GPU

```bash
mkdir -p out/m1/D
python3 apple_gpu/conv.py results/functions/x1_tables.npz results/apple_m1/x2_ref.npz constants/D_1.7B.npz out/m1
clang -O2 -fobjc-arc -framework Foundation -framework Metal apple_gpu/m1.m -o out/m1/run
out/m1/run <folder with the Qwen3-1.7B safetensors> out/m1 apple_gpu 128
```

## Limits

One GPU and the Qwen3 family only; head dimension 128; inputs padded to a multiple of 64 tokens. The KL divergence from the FP32
model is slightly larger than that of BF16 inference (0.00067 → 0.00094 for 1.7B, 0.00056 → 0.00076 for 4B). Section 7 of the
paper lists the remaining limits. Generative AI (Anthropic Claude) was used to write kernel code and run experiments.

## Licence

Source available for checking and reproducing the paper, all other rights reserved; no patent licence is granted. See `LICENSE`.
