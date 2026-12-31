# Hölder-Budget Kernels

Code, constants and measurement logs for the paper
**"Hölder-Budget Kernels: Fast LLM Inference with Identical Bits Across GPU Generations"** (Jinhoe Lee, preprint, December 2026).

**[한국어 설명](#한국어-설명) · [English](#english)**

## 한국어 설명

**GPU가 달라도 언어 모델이 비트까지 똑같은 답을 내게 하는 추론 커널입니다. 큰 행렬곱을 여러 번으로 나누지 않고 한 번에 계산합니다.**

| | HB 커널 |
|---|---|
| **같은 답** | Qwen3-8B와 14B가 생성한 글과 로그확률이 NVIDIA A100, H100, RTX PRO 6000에서 비트까지 같음 |
| **행렬곱** | **1번** (기존 정수 방식은 INT8 행렬곱 8~9번) |
| **걸리는 시간** | 기본 vLLM의 **1.04~1.12배** (H100, 8B·14B), **1.02~1.11배** (A100, 1.7B·4B). 질문을 읽고 256토큰을 생성하는 시간 |
| **모델** | 재학습이 필요 없고 가중치 파일을 바꾸지 않음 |

### 왜 답이 달라질까요?

컴퓨터의 소수 덧셈은 매번 반올림하기 때문에, 더하는 순서가 바뀌면 결과도 바뀔 수 있습니다. GPU가 쓰는 FP32 형식으로 계산하면
이렇게 됩니다.

```text
(16,777,216 + 1) + 1  =  16,777,216
 16,777,216 + (1 + 1) =  16,777,218
```

언어 모델은 행렬곱에서 이런 덧셈을 수없이 하는데, 더하는 순서는 GPU 종류와 함께 처리하는 요청 수에 따라 달라집니다. 처음에는
마지막 자리만 다르지만, 어느 순간 다른 단어가 나오고 그 뒤의 글이 달라집니다. A100의 기본 vLLM에서 함께 처리하는 요청 수만 32개에서
4개로 바꾸었더니 글 32개 중 21~22개가 달라졌습니다. HB에서는 하나도 달라지지 않았습니다.

비트까지 같으면 이런 일을 할 수 있습니다.

- **재현:** 다른 GPU에서 실험을 다시 해도 같은 결과를 얻습니다.
- **검증:** 서비스가 약속한 모델을 그대로 썼는지, 다른 GPU에서 다시 계산해 해시만 비교하면 됩니다.
- **강화학습:** 글을 생성할 때의 확률과 나중에 다시 계산한 확률을 정확히 맞출 수 있습니다.

### HB는 어떻게 해결할까요?

FP32는 크기가 2²⁴(16,777,216) 이하인 정수를 **반올림 없이** 더합니다. 합이 이 한도를 넘지 않으면 어떤 순서로 더해도 답이 같습니다.
문제는 합이 얼마나 커질지를 곱하기 **전에** 알아야 한다는 것입니다.

그 답을 주는 것이 **횔더(Hölder) 부등식**입니다. 두 벡터의 크기(노름)만 재면, 곱해 보지 않아도 합이 어디까지 커질 수 있는지 알 수
있습니다.

> 더하는 도중에 나오는 어떤 합도 **(벡터 A의 크기) × (벡터 B의 크기)** 를 넘지 않는다.

예를 들어 어텐션 점수를 구할 때 HB는 두 벡터를 정수로 바꾸면서 크기를 각각 4,096보다 작게 맞춥니다. 4,096 × 4,096 = 2²⁴이므로 합은
한도를 넘을 수 없고, GPU가 어떤 순서로 더하든 비트가 같습니다. 정수로 바꿀 때의 반올림도 모든 GPU에서 똑같이 합니다. 선형층의 긴
벡터는 1,280개 이하의 묶음으로 나누어 묶음마다 한도를 지키며, 이때도 행렬곱은 한 번입니다.

```mermaid
flowchart TB
  subgraph S1["기존 정수 방식"]
    direction LR
    A1["입력"] --> A2["8비트 조각 3개로<br/>나누기"] --> A3["INT8 행렬곱<br/><b>8~9번</b>"] --> A4["조각의 합을<br/>다시 합치기"] --> A5["같은 비트"]
  end
  subgraph S2["HB"]
    direction LR
    B1["입력"] --> B2["크기를 재서<br/>한도에 맞는 정수로"] --> B3["텐서 코어 행렬곱<br/><b>1번</b>"] --> B4["같은 비트"]
  end
  S1 ~~~ S2
```

### 다른 방법과 무엇이 다를까요?

| 서로 다른 GPU에서 비트를 맞추는 방법 | 선형층의 행렬곱 하나에 필요한 곱 | 다시 계산 |
|---|---|---|
| 정수를 조각으로 나누기 ([Canonifier](https://arxiv.org/abs/2612.08359), [SamePath](https://arxiv.org/abs/2612.11575) Cross, [BitExact LLM](https://arxiv.org/abs/2612.14014)) | INT8 행렬곱 8~9번 | 없음 |
| 먼저 계산하고 검사하기 ([Certunda](https://arxiv.org/abs/2612.12468), [CertiSum](https://arxiv.org/abs/2611.21584)) | 1번 | 검사를 통과하지 못하면 |
| **한도를 미리 맞추기 (HB)** | **1번** | **없음** |

- **한 번만 곱합니다.** 정수를 조각내지 않으므로 행렬곱 전용 장치인 텐서 코어로 한 번에 계산합니다.
- **검사하지 않습니다.** 곱하기 전에 이미 한도를 지켰으므로, 계산한 뒤에 확인하거나 다시 계산할 일이 없습니다.
- **GPU마다 알맞은 커널을 씁니다.** 더하는 순서를 맞출 필요가 없어서, A100용 커널과 H100용 커널은 계산 순서가 달라도 비트가 같습니다.

직접 확인하는 방법은 [Check it yourself](#check-it-yourself)에, 자세한 측정값은 바로 아래 영어 설명에 있습니다.

## English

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
