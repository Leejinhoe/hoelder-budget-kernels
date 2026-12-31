# HB kernels inside vLLM 0.35.0

A vLLM plugin that replaces only the arithmetic of Qwen3. Scheduling, continuous batching, KV blocks, prefix cache, CUDA graphs
and sampling are vLLM's own code. A KV block holds 64 tokens, which is one tile of the specification. `hbvllm/model.py` is the
model, `hb_paged.cu` holds the attention kernels for vLLM's KV blocks. `make_paged.py` generates `hb_paged.cu` and the headers
from `../kernels` by changing addresses only.

```bash
bash vllm_plugin/setup.sh
MODEL=Qwen3-1.7B SYS_=hb PART=bits,speed,e2e,serve envs/vl/bin/python vllm_plugin/measure.py > hb.log
```

| Variable | Values |
|---|---|
| `SYS_` | `hb`, `vllm` (default), `vllm_bi` (batch-invariant mode), `vllm_bi_common` (the same with the L4 tile table on every GPU) |
| `PART` | `bits`, `speed` (prompt, next token), `e2e` (prompt and 256 tokens), `serve` (128 mixed requests), `long` (needs `EXTRA='{"max_model_len":16640}'`) |
| `CLOCKS` | `default` or `default,900` (900 MHz needs the right to lock the clock) |

`python3 vllm_plugin/tables.py OUT LOG_FOLDER...` turns logs into tables. `unit.py` tests the attention kernels alone.

## Results

Logs: `results/vllm_inside_A100`, `results/vllm_inside_L4`; every time in `results/vllm_inside/tables.md`.
Time of a whole request (prompt of 512 to 4,096 tokens, 256 generated tokens), default vLLM = 1:

| GPU, clock | HB 1.7B | HB 4B | Batch-invariant, L4 table, 1.7B | Batch-invariant, L4 table, 4B |
|---|---|---|---|---|
| A100, default | 1.02–1.08 | 1.05–1.11 | 1.26–1.78 | 2.45–3.11 |
| L4, default | 1.10–1.13 | 1.10–1.11 | 1.04–1.14 | 1.18–1.33 |
| L4, 900 MHz | 1.16–1.21 | 1.14–1.18 | 1.07–1.33 | 1.39–1.76 |

With 1.7B on the L4 the batch-invariant mode was faster than HB in many conditions: vLLM's tile table for this GPU lists the
matrix sizes of Qwen3-1.7B. The kernels for the generation step were tuned for the A100 only.

HB returned the same 8,192 tokens and log-probabilities on the L4 and the A100 (SHA-256, first 16 digits):

| Model | Tokens | Log-probabilities |
|---|---|---|
| Qwen3-1.7B | `94f8ff35dcdb6d35` | `70c909eef2b05c30` |
| Qwen3-4B | `910a6302bddc4f24` | `d8768d0ff3ac4a22` |

Qwen3-8B and 14B on an H100 (whole request 1.04–1.12), and their bits on A100, H100 and RTX PRO 6000:
`results/vllm_inside_H100/tables.md` and `results/bits_8B_14B`.

## Notes

- The scripts are those of the measurements. Paths and comments were changed for this repository, and `setup.sh` was put together
  from the original build commands; this arranged version has not been run again on a GPU.
- `r_b_bicommon`, `r_d_bicommon` and `r_e_bicommon` are `vllm_bi_common`. On an L4 this is the mode's own table.
- BitExact LLM (`r_d_bitexact_llama`) was timed with Llama-3.2-1B and vLLM 0.32.0 on the A100, a GPU its code is not tuned for.
  These times are for reference and do not measure the method itself. `bitexact_model.py` prepares its model folder.
- Limits: one GPU, Qwen3 with head dimension 128, `block_size=64`, KV memory allocated in full at the start.
