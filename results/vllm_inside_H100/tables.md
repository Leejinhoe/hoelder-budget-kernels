# HB inside vLLM 0.35.0 on an NVIDIA H100 SXM 80 GB, Qwen3-8B and 14B

BF16 weights, default clock, 700 W, prefix cache off. Default vLLM and HB ran one after the other on the same GPU.
Ratio = time of HB / time of default vLLM (for tokens per second, the inverse).
Rows without a mark: `final_8B.log`, `final_14B.log`. Rows with *: `previous_8B.log`, `previous_14B.log`, measured with the
kernel revision just before the final one.

| Task | Size | 8B default | 8B HB | ratio | 14B default | 14B HB | ratio |
|---|---|---|---|---|---|---|---|
| prompt, ms | 1×1,024 | 26.95 | 28.85 | 1.07 | 48.25 | 53.55 | 1.11 |
| prompt, ms | 1×2,048 | 51.02 | 56.1 | 1.10 | 93.47 | 104.1 | 1.11 |
| prompt, ms | 4×1,024 | 99.72 | 109.1 | 1.09 | 183.1 | 199.5 | 1.09 |
| prompt, ms | 1×4,096 | 105.1 | 119.5 | 1.14 | 188.3 | 207.1 | 1.10 |
| prompt, ms * | 1×8,192 | 222.9 | 275.9 | 1.24 | 395.9 | 472.7 | 1.19 |
| next token, ms | 1 at a time | 6.651 | 6.798 | 1.02 | 10.99 | 11.26 | 1.02 |
| next token, ms | 8 at a time | 6.962 | 7.026 | 1.01 | 11.39 | 11.54 | 1.01 |
| next token, ms | 32 at a time | 7.754 | 8.132 | 1.05 | 12.23 | 12.98 | 1.06 |
| next token after 8,192 tokens, ms * | 1 at a time | 6.913 | 7.681 | 1.11 | 11.68 | 12.69 | 1.09 |
| next token after 8,192 tokens, ms * | 8 at a time | 9.621 | 11.25 | 1.17 | 15.14 | 17.03 | 1.12 |
| prompt and 256 tokens, ms * | 1×512 | 1,666 | 1,754 | 1.05 | 2,918 | 3,024 | 1.04 |
| prompt and 256 tokens, ms * | 1×1,024 | 1,669 | 1,814 | 1.09 | 2,941 | 3,103 | 1.06 |
| prompt and 256 tokens, ms * | 1×2,048 | 1,705 | 1,811 | 1.06 | 3,003 | 3,127 | 1.04 |
| prompt and 256 tokens, ms * | 1×4,096 | 1,785 | 1,913 | 1.07 | 3,126 | 3,281 | 1.05 |
| prompt and 256 tokens, ms * | 4×4,096 | 2,250 | 2,518 | 1.12 | 3,858 | 4,224 | 1.09 |
| 512 tokens each, tokens/s * | 1 at a time | 156.1 | 147 | 1.06 | 88.2 | 85.3 | 1.03 |
| 512 tokens each, tokens/s * | 8 at a time | 1,197 | 1,183 | 1.01 | 687.5 | 678.1 | 1.01 |
| 512 tokens each, tokens/s * | 64 at a time | 7,773 | 7,187 | 1.08 | 4,621 | 4,381 | 1.05 |
