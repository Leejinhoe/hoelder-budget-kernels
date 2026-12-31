# Bits of Qwen3-8B and 14B on A100, H100 and RTX PRO 6000

Each line `OP {"check": ...}` gives the hash found on this GPU (`here`), the hash recorded on the H100 (`h100`) and whether they
are equal. Lines with `"logits"` give the hash of all logits, computed outside vLLM.

| File | GPU | Content |
|---|---|---|
| `H100.log`, `H100_logits.log` | H100 SXM 80 GB | 8B and 14B |
| `A100_8B.log`, `A100_14B.log`, `A100_*_logits.log` | A100 SXM4 40 GB | 8B and 14B |
| `RTX_PRO_6000.log`, `RTX_PRO_6000_8B_logits.log` | RTX PRO 6000 Blackwell | 8B and 14B; logits of 8B only |
| `RTX_PRO_6000_four_models.log` | RTX PRO 6000 Blackwell | an earlier run of 1.7B, 4B, 8B and 14B |

In the earlier run all tokens are equal and the log-probabilities are not. There they still came from vLLM's own log-probability
kernel, which adds in another order on Blackwell. HB now computes them with a fixed order, and `RTX_PRO_6000.log` shows them equal.

Upload messages with local paths and account names were removed from the logs. Nothing else was changed.
