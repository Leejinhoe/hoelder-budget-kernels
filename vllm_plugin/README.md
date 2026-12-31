# HB kernels inside vLLM 0.35.0

A vLLM plugin that replaces only the arithmetic of Qwen3. Scheduling, continuous batching, KV blocks, prefix cache, CUDA graphs
and sampling are vLLM's own code. A KV block holds 64 tokens, which is one tile of the specification. `hbvllm/model.py` is the
model.

| File | Content |
|---|---|
| `hb_paged.cu` with `hb_fus.h`, `hb_att.h`, `hb_attention_base.h`, `hb_dec.h` | attention for vLLM's KV blocks, and normalisation, RoPE and SiLU |
| `hb_linear_wide.cu`, `hb_linear_few.h` | linear layers for A100, L4 and RTX PRO 6000 |
| `hb_linear_90.cu`, `hb_attention_90.cu` | linear layers and prompt attention for the H100: `wgmma` products and TMA copies |
| `pick90.json` | the fastest tile of `hb_linear_90.cu` for the matrix sizes of 8B and 14B, measured on an H100; 1.7B and 4B use the nearest size and are not tuned there |
| `hb_logprob.h` | log-probabilities with one fixed order of additions |
| `make_paged.py` | wrote the first version of `hb_paged.cu` and its headers from `../kernels`, by changing addresses only |

`hb_paged.cu` and `hb_fus.h` were extended by hand after that. All tiles and all versions of a kernel give the same bits.

```bash
bash vllm_plugin/setup.sh
MODEL=Qwen3-1.7B SYS_=hb PART=bits,speed,e2e,serve envs/vl/bin/python vllm_plugin/measure.py > hb.log
```

| Variable | Values |
|---|---|
| `SYS_` | `hb`, `vllm` (default), `vllm_bi` (batch-invariant mode), `vllm_bi_common` (the same with the L4 tile table on every GPU) |
| `PART` | `bits`, `speed` (prompt, next token), `e2e` (prompt and 256 tokens), `serve` (128 mixed requests), `long` (needs `EXTRA='{"max_model_len":16640}'`) |
| `CLOCKS` | `default` or `default,900` (900 MHz needs the right to lock the clock) |
| `HB_TUNE` | which GPU's speed choices to use; `80` for the H100 (as in the measurements). It does not change the bits |
| `HB_SM90` | `0` leaves out the H100 kernels and uses the A100 code, compiled for the H100 |

`python3 vllm_plugin/tables.py OUT LOG_FOLDER...` turns logs into tables. `unit.py` tests the attention kernels alone.

### Qwen3-8B and 14B, and the H100

```bash
MODELS="Qwen/Qwen3-8B Qwen/Qwen3-14B" bash vllm_plugin/setup.sh
TG=8B HB_TUNE=80 envs/vl/bin/python vllm_plugin/bits.py          # bits against the recorded hashes
MODEL=Qwen3-8B SYS_=hb PART=speed,e2e HB_TUNE=80 envs/vl/bin/python vllm_plugin/measure.py > hb_8B.log
MODEL=Qwen3-8B SYS_=hb HB_TUNE=80 envs/vl/bin/python vllm_plugin/long_requests.py > hb_8B_long.log
```

The H100 and RTX PRO 6000 kernels were built with CUDA 13.0. `setup.sh` recognises A100, H100 and RTX PRO 6000 Blackwell by name
and builds for the L4 on any other GPU. `bits.py` takes the share of GPU memory from `MEM` and the largest number of tokens per
step from `MBT`. The default values fit an A100 with 40 GB; the H100 and the RTX PRO 6000 ran with `MEM=.8 MBT=8192`.

`tests/linear_90.py` and `tests/attention_90.py` compare the H100 kernels with the kernels of the paper. `tests/bf16x2.py` tries
every input of the packed BF16 instructions. `experiments/t50_const.py` makes the constants of a new model.

## Results

Logs: `results/vllm_inside_A100`, `results/vllm_inside_L4`; every time in `results/vllm_inside/tables.md`.
Time of a whole request (prompt of 512 to 4,096 tokens, 256 generated tokens), default vLLM = 1:

| GPU, clock | HB 1.7B | HB 4B | Batch-invariant, L4 table, 1.7B | Batch-invariant, L4 table, 4B |
|---|---|---|---|---|
| A100, default | 1.02–1.08 | 1.05–1.11 | 1.26–1.78 | 2.45–3.11 |
| L4, default | 1.10–1.13 | 1.10–1.11 | 1.04–1.14 | 1.18–1.33 |
| L4, 900 MHz | 1.16–1.21 | 1.14–1.18 | 1.07–1.33 | 1.39–1.76 |

With 1.7B on the L4 the batch-invariant mode was faster than HB in many conditions: vLLM's tile table for this GPU lists the
matrix sizes of Qwen3-1.7B. These L4 runs used generation-step kernels that were tuned for the A100 only.

HB returned the same 8,192 tokens and log-probabilities on the L4 and the A100 (SHA-256, first 16 digits):

| Model | Tokens | Log-probabilities |
|---|---|---|
| Qwen3-1.7B | `94f8ff35dcdb6d35` | `70c909eef2b05c30` |
| Qwen3-4B | `910a6302bddc4f24` | `d8768d0ff3ac4a22` |

Qwen3-8B and 14B on an H100 (whole request 1.04–1.12), and their bits on A100, H100 and RTX PRO 6000:
`results/vllm_inside_H100/tables.md` and `results/bits_8B_14B`.

## Notes

- Which version was measured: the 1.7B and 4B results on the A100 and the L4 come from the files in commit `a24b8e5`. The 8B and 14B
  hashes on the H100 and the RTX PRO 6000 come from the present files, and so do the H100 times without a * in
  `results/vllm_inside_H100/tables.md`, which were taken just before `hb_logprob.h` was added. The A100 hashes of 8B and 14B are
  also from before `hb_logprob.h`: their log-probabilities were computed by vLLM's own kernel, which adds in the same order on the
  A100. `hb_logprob.h` has not been run inside vLLM on an A100 or L4.
- The scripts are those of the measurements. Paths and comments were changed for this repository, and `setup.sh` was put together
  from the original build commands; this arranged version has not been run again on a GPU.
- `r_b_bicommon`, `r_d_bicommon` and `r_e_bicommon` are `vllm_bi_common`. On an L4 this is the mode's own table.
- BitExact LLM (`r_d_bitexact_llama`) was timed with Llama-3.2-1B and vLLM 0.32.0 on the A100, a GPU its code is not tuned for.
  These times are for reference and do not measure the method itself. `bitexact_model.py` prepares its model folder.
- Limits: one GPU, Qwen3 with head dimension 128, `block_size=64`, KV memory allocated in full at the start.
