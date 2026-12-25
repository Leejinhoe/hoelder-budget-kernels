| GPU | clock | model | task | size | system | ms | default vLLM = 1 |
|---|---|---|---|---|---|---|---|
| A100 | default | Qwen3-1.7B | prompt | (1, 1024) | HB | 24.89 | 0.930 |
| A100 | default | Qwen3-1.7B | prompt | (1, 1024) | default vLLM | 26.75 | 1.000 |
| A100 | default | Qwen3-1.7B | prompt | (1, 1024) | batch-invariant vLLM | 27.36 | 1.023 |
| A100 | default | Qwen3-1.7B | prompt | (1, 1024) | batch-invariant vLLM, L4 tile table | 45.19 | 1.689 |
| A100 | default | Qwen3-1.7B | prompt | (1, 2048) | HB | 42.26 | 1.044 |
| A100 | default | Qwen3-1.7B | prompt | (1, 2048) | default vLLM | 40.46 | 1.000 |
| A100 | default | Qwen3-1.7B | prompt | (1, 2048) | batch-invariant vLLM | 44.13 | 1.091 |
| A100 | default | Qwen3-1.7B | prompt | (1, 2048) | batch-invariant vLLM, L4 tile table | 49.86 | 1.232 |
| A100 | default | Qwen3-1.7B | prompt | (4, 1024) | HB | 77.28 | 1.031 |
| A100 | default | Qwen3-1.7B | prompt | (4, 1024) | default vLLM | 74.97 | 1.000 |
| A100 | default | Qwen3-1.7B | prompt | (4, 1024) | batch-invariant vLLM | 83.81 | 1.118 |
| A100 | default | Qwen3-1.7B | prompt | (4, 1024) | batch-invariant vLLM, L4 tile table | 113.24 | 1.510 |
| A100 | default | Qwen3-1.7B | prompt | (1, 4096) | HB | 81.21 | 1.081 |
| A100 | default | Qwen3-1.7B | prompt | (1, 4096) | default vLLM | 75.09 | 1.000 |
| A100 | default | Qwen3-1.7B | prompt | (1, 4096) | batch-invariant vLLM | 83.01 | 1.105 |
| A100 | default | Qwen3-1.7B | prompt | (1, 4096) | batch-invariant vLLM, L4 tile table | 96.28 | 1.282 |
| A100 | default | Qwen3-1.7B | next token | 1 | HB | 4.35 | 1.032 |
| A100 | default | Qwen3-1.7B | next token | 1 | default vLLM | 4.21 | 1.000 |
| A100 | default | Qwen3-1.7B | next token | 1 | batch-invariant vLLM | 11.92 | 2.827 |
| A100 | default | Qwen3-1.7B | next token | 1 | batch-invariant vLLM, L4 tile table | 5.20 | 1.233 |
| A100 | default | Qwen3-1.7B | next token | 8 | HB | 4.92 | 1.052 |
| A100 | default | Qwen3-1.7B | next token | 8 | default vLLM | 4.67 | 1.000 |
| A100 | default | Qwen3-1.7B | next token | 8 | batch-invariant vLLM | 11.88 | 2.542 |
| A100 | default | Qwen3-1.7B | next token | 8 | batch-invariant vLLM, L4 tile table | 6.00 | 1.283 |
| A100 | default | Qwen3-1.7B | next token | 32 | HB | 6.88 | 1.107 |
| A100 | default | Qwen3-1.7B | next token | 32 | default vLLM | 6.21 | 1.000 |
| A100 | default | Qwen3-1.7B | next token | 32 | batch-invariant vLLM | 12.36 | 1.989 |
| A100 | default | Qwen3-1.7B | next token | 32 | batch-invariant vLLM, L4 tile table | 7.23 | 1.164 |
| A100 | default | Qwen3-1.7B | whole request | (1, 512) | HB | 1127.10 | 1.022 |
| A100 | default | Qwen3-1.7B | whole request | (1, 512) | default vLLM | 1102.30 | 1.000 |
| A100 | default | Qwen3-1.7B | whole request | (1, 512) | batch-invariant vLLM | 3077.60 | 2.792 |
| A100 | default | Qwen3-1.7B | whole request | (1, 512) | batch-invariant vLLM, L4 tile table | 1384.80 | 1.256 |
| A100 | default | Qwen3-1.7B | whole request | (1, 1024) | HB | 1150.00 | 1.019 |
| A100 | default | Qwen3-1.7B | whole request | (1, 1024) | default vLLM | 1128.70 | 1.000 |
| A100 | default | Qwen3-1.7B | whole request | (1, 1024) | batch-invariant vLLM | 3189.70 | 2.826 |
| A100 | default | Qwen3-1.7B | whole request | (1, 1024) | batch-invariant vLLM, L4 tile table | 1496.30 | 1.326 |
| A100 | default | Qwen3-1.7B | whole request | (1, 2048) | HB | 1195.20 | 1.024 |
| A100 | default | Qwen3-1.7B | whole request | (1, 2048) | default vLLM | 1166.70 | 1.000 |
| A100 | default | Qwen3-1.7B | whole request | (1, 2048) | batch-invariant vLLM | 3427.20 | 2.938 |
| A100 | default | Qwen3-1.7B | whole request | (1, 2048) | batch-invariant vLLM, L4 tile table | 1721.40 | 1.475 |
| A100 | default | Qwen3-1.7B | whole request | (1, 4096) | HB | 1295.10 | 1.044 |
| A100 | default | Qwen3-1.7B | whole request | (1, 4096) | default vLLM | 1240.40 | 1.000 |
| A100 | default | Qwen3-1.7B | whole request | (1, 4096) | batch-invariant vLLM | 3907.50 | 3.150 |
| A100 | default | Qwen3-1.7B | whole request | (1, 4096) | batch-invariant vLLM, L4 tile table | 2208.50 | 1.780 |
| A100 | default | Qwen3-1.7B | whole request | (4, 4096) | HB | 1852.20 | 1.078 |
| A100 | default | Qwen3-1.7B | whole request | (4, 4096) | default vLLM | 1718.70 | 1.000 |
| A100 | default | Qwen3-1.7B | whole request | (4, 4096) | batch-invariant vLLM | 4167.50 | 2.425 |
| A100 | default | Qwen3-1.7B | whole request | (4, 4096) | batch-invariant vLLM, L4 tile table | 2573.40 | 1.497 |
| A100 | default | Qwen3-1.7B | 128 mixed requests | 0 | HB | 8165.00 | 1.074 |
| A100 | default | Qwen3-1.7B | 128 mixed requests | 0 | default vLLM | 7600.00 | 1.000 |
| A100 | default | Qwen3-1.7B | 128 mixed requests | 0 | batch-invariant vLLM | 12125.00 | 1.595 |
| A100 | default | Qwen3-1.7B | 128 mixed requests | 0 | batch-invariant vLLM, L4 tile table | 9837.00 | 1.294 |
| A100 | default | Qwen3-4B | prompt | (1, 1024) | HB | 49.86 | 1.157 |
| A100 | default | Qwen3-4B | prompt | (1, 1024) | default vLLM | 43.10 | 1.000 |
| A100 | default | Qwen3-4B | prompt | (1, 1024) | batch-invariant vLLM | 52.20 | 1.211 |
| A100 | default | Qwen3-4B | prompt | (1, 1024) | batch-invariant vLLM, L4 tile table | 51.80 | 1.202 |
| A100 | default | Qwen3-4B | prompt | (1, 2048) | HB | 89.71 | 1.081 |
| A100 | default | Qwen3-4B | prompt | (1, 2048) | default vLLM | 83.02 | 1.000 |
| A100 | default | Qwen3-4B | prompt | (1, 2048) | batch-invariant vLLM | 93.72 | 1.129 |
| A100 | default | Qwen3-4B | prompt | (1, 2048) | batch-invariant vLLM, L4 tile table | 93.56 | 1.127 |
| A100 | default | Qwen3-4B | prompt | (4, 1024) | HB | 172.58 | 1.110 |
| A100 | default | Qwen3-4B | prompt | (4, 1024) | default vLLM | 155.47 | 1.000 |
| A100 | default | Qwen3-4B | prompt | (4, 1024) | batch-invariant vLLM | 181.04 | 1.165 |
| A100 | default | Qwen3-4B | prompt | (4, 1024) | batch-invariant vLLM, L4 tile table | 180.97 | 1.164 |
| A100 | default | Qwen3-4B | prompt | (1, 4096) | HB | 186.35 | 1.123 |
| A100 | default | Qwen3-4B | prompt | (1, 4096) | default vLLM | 165.92 | 1.000 |
| A100 | default | Qwen3-4B | prompt | (1, 4096) | batch-invariant vLLM | 193.26 | 1.165 |
| A100 | default | Qwen3-4B | prompt | (1, 4096) | batch-invariant vLLM, L4 tile table | 193.22 | 1.165 |
| A100 | default | Qwen3-4B | next token | 1 | HB | 8.65 | 1.059 |
| A100 | default | Qwen3-4B | next token | 1 | default vLLM | 8.16 | 1.000 |
| A100 | default | Qwen3-4B | next token | 1 | batch-invariant vLLM | 24.17 | 2.961 |
| A100 | default | Qwen3-4B | next token | 1 | batch-invariant vLLM, L4 tile table | 24.10 | 2.952 |
| A100 | default | Qwen3-4B | next token | 8 | HB | 9.43 | 1.085 |
| A100 | default | Qwen3-4B | next token | 8 | default vLLM | 8.69 | 1.000 |
| A100 | default | Qwen3-4B | next token | 8 | batch-invariant vLLM | 24.02 | 2.763 |
| A100 | default | Qwen3-4B | next token | 8 | batch-invariant vLLM, L4 tile table | 23.82 | 2.741 |
| A100 | default | Qwen3-4B | next token | 32 | HB | 12.30 | 1.148 |
| A100 | default | Qwen3-4B | next token | 32 | default vLLM | 10.71 | 1.000 |
| A100 | default | Qwen3-4B | next token | 32 | batch-invariant vLLM | 23.59 | 2.202 |
| A100 | default | Qwen3-4B | next token | 32 | batch-invariant vLLM, L4 tile table | 23.41 | 2.185 |
| A100 | default | Qwen3-4B | whole request | (1, 512) | HB | 2235.50 | 1.059 |
| A100 | default | Qwen3-4B | whole request | (1, 512) | default vLLM | 2110.60 | 1.000 |
| A100 | default | Qwen3-4B | whole request | (1, 512) | batch-invariant vLLM | 6211.80 | 2.943 |
| A100 | default | Qwen3-4B | whole request | (1, 512) | batch-invariant vLLM, L4 tile table | 6192.50 | 2.934 |
| A100 | default | Qwen3-4B | whole request | (1, 1024) | HB | 2277.50 | 1.055 |
| A100 | default | Qwen3-4B | whole request | (1, 1024) | default vLLM | 2158.80 | 1.000 |
| A100 | default | Qwen3-4B | whole request | (1, 1024) | batch-invariant vLLM | 6378.10 | 2.954 |
| A100 | default | Qwen3-4B | whole request | (1, 1024) | batch-invariant vLLM, L4 tile table | 6358.60 | 2.945 |
| A100 | default | Qwen3-4B | whole request | (1, 2048) | HB | 2357.70 | 1.057 |
| A100 | default | Qwen3-4B | whole request | (1, 2048) | default vLLM | 2229.80 | 1.000 |
| A100 | default | Qwen3-4B | whole request | (1, 2048) | batch-invariant vLLM | 6705.60 | 3.007 |
| A100 | default | Qwen3-4B | whole request | (1, 2048) | batch-invariant vLLM, L4 tile table | 6685.90 | 2.998 |
| A100 | default | Qwen3-4B | whole request | (1, 4096) | HB | 2536.20 | 1.074 |
| A100 | default | Qwen3-4B | whole request | (1, 4096) | default vLLM | 2362.10 | 1.000 |
| A100 | default | Qwen3-4B | whole request | (1, 4096) | batch-invariant vLLM | 7377.70 | 3.123 |
| A100 | default | Qwen3-4B | whole request | (1, 4096) | batch-invariant vLLM, L4 tile table | 7357.70 | 3.115 |
| A100 | default | Qwen3-4B | whole request | (4, 4096) | HB | 3558.90 | 1.111 |
| A100 | default | Qwen3-4B | whole request | (4, 4096) | default vLLM | 3201.80 | 1.000 |
| A100 | default | Qwen3-4B | whole request | (4, 4096) | batch-invariant vLLM | 7988.00 | 2.495 |
| A100 | default | Qwen3-4B | whole request | (4, 4096) | batch-invariant vLLM, L4 tile table | 7860.00 | 2.455 |
| A100 | default | Qwen3-4B | 128 mixed requests | 0 | HB | 15685.00 | 1.108 |
| A100 | default | Qwen3-4B | 128 mixed requests | 0 | default vLLM | 14151.00 | 1.000 |
| A100 | default | Qwen3-4B | 128 mixed requests | 0 | batch-invariant vLLM | 24139.00 | 1.706 |
| A100 | default | Qwen3-4B | 128 mixed requests | 0 | batch-invariant vLLM, L4 tile table | 24001.00 | 1.696 |
| A100 | default | Qwen3-1.7B | long prompt | (1, 8192) | HB | 180.40 | 1.155 |
| A100 | default | Qwen3-1.7B | long prompt | (1, 8192) | default vLLM | 156.20 | 1.000 |
| A100 | default | Qwen3-1.7B | long prompt | (1, 16384) | HB | 473.10 | 1.212 |
| A100 | default | Qwen3-1.7B | long prompt | (1, 16384) | default vLLM | 390.50 | 1.000 |
| A100 | default | Qwen3-1.7B | long prompt | (4, 8192) | HB | 715.80 | 1.159 |
| A100 | default | Qwen3-1.7B | long prompt | (4, 8192) | default vLLM | 617.70 | 1.000 |
| A100 | default | Qwen3-4B | long prompt | (1, 8192) | HB | 436.00 | 1.179 |
| A100 | default | Qwen3-4B | long prompt | (1, 8192) | default vLLM | 369.80 | 1.000 |
| A100 | default | Qwen3-4B | long prompt | (1, 16384) | HB | 1153.10 | 1.217 |
| A100 | default | Qwen3-4B | long prompt | (1, 16384) | default vLLM | 947.80 | 1.000 |
| A100 | default | Qwen3-4B | long prompt | (4, 8192) | HB | 1748.60 | 1.177 |
| A100 | default | Qwen3-4B | long prompt | (4, 8192) | default vLLM | 1485.30 | 1.000 |
| A100 | default | Llama-3.2-1B | prompt | (1, 1024) | batch-invariant vLLM | 20.52 | 1.308 |
| A100 | default | Llama-3.2-1B | prompt | (1, 1024) | BitExact (exact) | 111.39 | 7.099 |
| A100 | default | Llama-3.2-1B | prompt | (1, 1024) | default vLLM 0.32.0 | 15.69 | 1.000 |
| A100 | default | Llama-3.2-1B | prompt | (1, 2048) | batch-invariant vLLM | 33.66 | 1.234 |
| A100 | default | Llama-3.2-1B | prompt | (1, 2048) | BitExact (exact) | 249.93 | 9.165 |
| A100 | default | Llama-3.2-1B | prompt | (1, 2048) | default vLLM 0.32.0 | 27.27 | 1.000 |
| A100 | default | Llama-3.2-1B | prompt | (4, 1024) | batch-invariant vLLM | 62.08 | 1.277 |
| A100 | default | Llama-3.2-1B | prompt | (4, 1024) | BitExact (exact) | 419.30 | 8.622 |
| A100 | default | Llama-3.2-1B | prompt | (4, 1024) | default vLLM 0.32.0 | 48.63 | 1.000 |
| A100 | default | Llama-3.2-1B | prompt | (1, 4096) | batch-invariant vLLM | 62.22 | 1.232 |
| A100 | default | Llama-3.2-1B | prompt | (1, 4096) | BitExact (exact) | 644.41 | 12.755 |
| A100 | default | Llama-3.2-1B | prompt | (1, 4096) | default vLLM 0.32.0 | 50.52 | 1.000 |
| A100 | default | Llama-3.2-1B | next token | 1 | batch-invariant vLLM | 9.15 | 3.165 |
| A100 | default | Llama-3.2-1B | next token | 1 | BitExact (exact) | 6.08 | 2.102 |
| A100 | default | Llama-3.2-1B | next token | 1 | default vLLM 0.32.0 | 2.89 | 1.000 |
| A100 | default | Llama-3.2-1B | next token | 8 | batch-invariant vLLM | 9.07 | 2.907 |
| A100 | default | Llama-3.2-1B | next token | 8 | BitExact (exact) | 6.72 | 2.154 |
| A100 | default | Llama-3.2-1B | next token | 8 | default vLLM 0.32.0 | 3.12 | 1.000 |
| A100 | default | Llama-3.2-1B | next token | 32 | batch-invariant vLLM | 8.81 | 2.457 |
| A100 | default | Llama-3.2-1B | next token | 32 | BitExact (exact) | 9.96 | 2.776 |
| A100 | default | Llama-3.2-1B | next token | 32 | default vLLM 0.32.0 | 3.59 | 1.000 |
| A100 | default | Llama-3.2-1B | whole request | (1, 512) | batch-invariant vLLM | 2351.30 | 3.129 |
| A100 | default | Llama-3.2-1B | whole request | (1, 512) | BitExact (exact) | 1606.10 | 2.138 |
| A100 | default | Llama-3.2-1B | whole request | (1, 512) | default vLLM 0.32.0 | 751.40 | 1.000 |
| A100 | default | Llama-3.2-1B | whole request | (1, 1024) | batch-invariant vLLM | 2396.20 | 3.178 |
| A100 | default | Llama-3.2-1B | whole request | (1, 1024) | BitExact (exact) | 1667.80 | 2.212 |
| A100 | default | Llama-3.2-1B | whole request | (1, 1024) | default vLLM 0.32.0 | 754.00 | 1.000 |
| A100 | default | Llama-3.2-1B | whole request | (1, 2048) | batch-invariant vLLM | 2484.00 | 3.174 |
| A100 | default | Llama-3.2-1B | whole request | (1, 2048) | BitExact (exact) | 1820.90 | 2.327 |
| A100 | default | Llama-3.2-1B | whole request | (1, 2048) | default vLLM 0.32.0 | 782.50 | 1.000 |
| A100 | default | Llama-3.2-1B | whole request | (1, 4096) | batch-invariant vLLM | 2662.70 | 3.264 |
| A100 | default | Llama-3.2-1B | whole request | (1, 4096) | BitExact (exact) | 2251.80 | 2.761 |
| A100 | default | Llama-3.2-1B | whole request | (1, 4096) | default vLLM 0.32.0 | 815.70 | 1.000 |
| A100 | default | Llama-3.2-1B | whole request | (4, 4096) | batch-invariant vLLM | 2853.10 | 2.740 |
| A100 | default | Llama-3.2-1B | whole request | (4, 4096) | BitExact (exact) | 4505.30 | 4.327 |
| A100 | default | Llama-3.2-1B | whole request | (4, 4096) | default vLLM 0.32.0 | 1041.30 | 1.000 |
| A100 | default | Llama-3.2-1B | 128 mixed requests | 0 | batch-invariant vLLM | 8481.00 | 1.885 |
| A100 | default | Llama-3.2-1B | 128 mixed requests | 0 | BitExact (exact) | 22517.00 | 5.005 |
| A100 | default | Llama-3.2-1B | 128 mixed requests | 0 | default vLLM 0.32.0 | 4499.00 | 1.000 |
| L4 | default | Qwen3-1.7B | prompt | (1, 1024) | batch-invariant vLLM, L4 tile table | 79.60 | 1.103 |
| L4 | default | Qwen3-1.7B | prompt | (1, 1024) | HB | 71.66 | 0.993 |
| L4 | default | Qwen3-1.7B | prompt | (1, 1024) | default vLLM | 72.18 | 1.000 |
| L4 | default | Qwen3-1.7B | prompt | (1, 2048) | batch-invariant vLLM, L4 tile table | 159.60 | 1.131 |
| L4 | default | Qwen3-1.7B | prompt | (1, 2048) | HB | 132.32 | 0.938 |
| L4 | default | Qwen3-1.7B | prompt | (1, 2048) | default vLLM | 141.08 | 1.000 |
| L4 | default | Qwen3-1.7B | prompt | (4, 1024) | batch-invariant vLLM, L4 tile table | 308.31 | 1.128 |
| L4 | default | Qwen3-1.7B | prompt | (4, 1024) | HB | 254.92 | 0.933 |
| L4 | default | Qwen3-1.7B | prompt | (4, 1024) | default vLLM | 273.30 | 1.000 |
| L4 | default | Qwen3-1.7B | prompt | (1, 4096) | batch-invariant vLLM, L4 tile table | 333.26 | 1.135 |
| L4 | default | Qwen3-1.7B | prompt | (1, 4096) | HB | 278.89 | 0.950 |
| L4 | default | Qwen3-1.7B | prompt | (1, 4096) | default vLLM | 293.71 | 1.000 |
| L4 | default | Qwen3-1.7B | next token | 1 | batch-invariant vLLM, L4 tile table | 15.93 | 1.069 |
| L4 | default | Qwen3-1.7B | next token | 1 | HB | 16.76 | 1.125 |
| L4 | default | Qwen3-1.7B | next token | 1 | default vLLM | 14.90 | 1.000 |
| L4 | default | Qwen3-1.7B | next token | 8 | batch-invariant vLLM, L4 tile table | 18.27 | 1.054 |
| L4 | default | Qwen3-1.7B | next token | 8 | HB | 18.96 | 1.094 |
| L4 | default | Qwen3-1.7B | next token | 8 | default vLLM | 17.33 | 1.000 |
| L4 | default | Qwen3-1.7B | next token | 32 | batch-invariant vLLM, L4 tile table | 25.36 | 1.027 |
| L4 | default | Qwen3-1.7B | next token | 32 | HB | 26.02 | 1.054 |
| L4 | default | Qwen3-1.7B | next token | 32 | default vLLM | 24.70 | 1.000 |
| L4 | default | Qwen3-1.7B | whole request | (1, 512) | batch-invariant vLLM, L4 tile table | 4115.10 | 1.075 |
| L4 | default | Qwen3-1.7B | whole request | (1, 512) | HB | 4327.00 | 1.130 |
| L4 | default | Qwen3-1.7B | whole request | (1, 512) | default vLLM | 3829.80 | 1.000 |
| L4 | default | Qwen3-1.7B | whole request | (1, 1024) | batch-invariant vLLM, L4 tile table | 4256.60 | 1.084 |
| L4 | default | Qwen3-1.7B | whole request | (1, 1024) | HB | 4428.40 | 1.128 |
| L4 | default | Qwen3-1.7B | whole request | (1, 1024) | default vLLM | 3925.20 | 1.000 |
| L4 | default | Qwen3-1.7B | whole request | (1, 2048) | batch-invariant vLLM, L4 tile table | 4551.00 | 1.103 |
| L4 | default | Qwen3-1.7B | whole request | (1, 2048) | HB | 4634.20 | 1.123 |
| L4 | default | Qwen3-1.7B | whole request | (1, 2048) | default vLLM | 4125.40 | 1.000 |
| L4 | default | Qwen3-1.7B | whole request | (1, 4096) | batch-invariant vLLM, L4 tile table | 5145.10 | 1.143 |
| L4 | default | Qwen3-1.7B | whole request | (1, 4096) | HB | 5057.20 | 1.123 |
| L4 | default | Qwen3-1.7B | whole request | (1, 4096) | default vLLM | 4502.20 | 1.000 |
| L4 | default | Qwen3-1.7B | whole request | (4, 4096) | batch-invariant vLLM, L4 tile table | 7245.00 | 1.044 |
| L4 | default | Qwen3-1.7B | whole request | (4, 4096) | HB | 7630.50 | 1.100 |
| L4 | default | Qwen3-1.7B | whole request | (4, 4096) | default vLLM | 6938.70 | 1.000 |
| L4 | default | Qwen3-1.7B | 128 mixed requests | 0 | batch-invariant vLLM, L4 tile table | 32448.00 | 1.069 |
| L4 | default | Qwen3-1.7B | 128 mixed requests | 0 | HB | 30738.00 | 1.013 |
| L4 | default | Qwen3-1.7B | 128 mixed requests | 0 | default vLLM | 30341.00 | 1.000 |
| L4 | 900 | Qwen3-1.7B | prompt | (1, 1024) | batch-invariant vLLM, L4 tile table | 99.74 | 1.193 |
| L4 | 900 | Qwen3-1.7B | prompt | (1, 1024) | HB | 88.18 | 1.055 |
| L4 | 900 | Qwen3-1.7B | prompt | (1, 1024) | default vLLM | 83.58 | 1.000 |
| L4 | 900 | Qwen3-1.7B | prompt | (1, 2048) | batch-invariant vLLM, L4 tile table | 197.87 | 1.206 |
| L4 | 900 | Qwen3-1.7B | prompt | (1, 2048) | HB | 168.94 | 1.030 |
| L4 | 900 | Qwen3-1.7B | prompt | (1, 2048) | default vLLM | 164.02 | 1.000 |
| L4 | 900 | Qwen3-1.7B | prompt | (4, 1024) | batch-invariant vLLM, L4 tile table | 376.71 | 1.228 |
| L4 | 900 | Qwen3-1.7B | prompt | (4, 1024) | HB | 323.22 | 1.054 |
| L4 | 900 | Qwen3-1.7B | prompt | (4, 1024) | default vLLM | 306.73 | 1.000 |
| L4 | 900 | Qwen3-1.7B | prompt | (1, 4096) | batch-invariant vLLM, L4 tile table | 409.84 | 1.200 |
| L4 | 900 | Qwen3-1.7B | prompt | (1, 4096) | HB | 351.87 | 1.030 |
| L4 | 900 | Qwen3-1.7B | prompt | (1, 4096) | default vLLM | 341.56 | 1.000 |
| L4 | 900 | Qwen3-1.7B | next token | 1 | batch-invariant vLLM, L4 tile table | 17.30 | 1.107 |
| L4 | 900 | Qwen3-1.7B | next token | 1 | HB | 18.18 | 1.164 |
| L4 | 900 | Qwen3-1.7B | next token | 1 | default vLLM | 15.62 | 1.000 |
| L4 | 900 | Qwen3-1.7B | next token | 8 | batch-invariant vLLM, L4 tile table | 20.12 | 1.091 |
| L4 | 900 | Qwen3-1.7B | next token | 8 | HB | 20.61 | 1.117 |
| L4 | 900 | Qwen3-1.7B | next token | 8 | default vLLM | 18.45 | 1.000 |
| L4 | 900 | Qwen3-1.7B | next token | 32 | batch-invariant vLLM, L4 tile table | 27.64 | 1.042 |
| L4 | 900 | Qwen3-1.7B | next token | 32 | HB | 27.90 | 1.052 |
| L4 | 900 | Qwen3-1.7B | next token | 32 | default vLLM | 26.53 | 1.000 |
| L4 | 900 | Qwen3-1.7B | whole request | (1, 512) | batch-invariant vLLM, L4 tile table | 4495.00 | 1.114 |
| L4 | 900 | Qwen3-1.7B | whole request | (1, 512) | HB | 4692.40 | 1.163 |
| L4 | 900 | Qwen3-1.7B | whole request | (1, 512) | default vLLM | 4035.70 | 1.000 |
| L4 | 900 | Qwen3-1.7B | whole request | (1, 1024) | batch-invariant vLLM, L4 tile table | 4750.60 | 1.142 |
| L4 | 900 | Qwen3-1.7B | whole request | (1, 1024) | HB | 4839.70 | 1.164 |
| L4 | 900 | Qwen3-1.7B | whole request | (1, 1024) | default vLLM | 4158.80 | 1.000 |
| L4 | 900 | Qwen3-1.7B | whole request | (1, 2048) | batch-invariant vLLM, L4 tile table | 5275.00 | 1.205 |
| L4 | 900 | Qwen3-1.7B | whole request | (1, 2048) | HB | 5136.30 | 1.173 |
| L4 | 900 | Qwen3-1.7B | whole request | (1, 2048) | default vLLM | 4377.90 | 1.000 |
| L4 | 900 | Qwen3-1.7B | whole request | (1, 4096) | batch-invariant vLLM, L4 tile table | 6341.90 | 1.333 |
| L4 | 900 | Qwen3-1.7B | whole request | (1, 4096) | HB | 5750.80 | 1.208 |
| L4 | 900 | Qwen3-1.7B | whole request | (1, 4096) | default vLLM | 4759.00 | 1.000 |
| L4 | 900 | Qwen3-1.7B | whole request | (4, 4096) | batch-invariant vLLM, L4 tile table | 7944.90 | 1.071 |
| L4 | 900 | Qwen3-1.7B | whole request | (4, 4096) | HB | 8571.20 | 1.155 |
| L4 | 900 | Qwen3-1.7B | whole request | (4, 4096) | default vLLM | 7419.50 | 1.000 |
| L4 | 900 | Qwen3-1.7B | 128 mixed requests | 0 | batch-invariant vLLM, L4 tile table | 36592.00 | 1.101 |
| L4 | 900 | Qwen3-1.7B | 128 mixed requests | 0 | HB | 34251.00 | 1.030 |
| L4 | 900 | Qwen3-1.7B | 128 mixed requests | 0 | default vLLM | 33242.00 | 1.000 |
| L4 | default | Qwen3-4B | prompt | (1, 1024) | batch-invariant vLLM, L4 tile table | 168.61 | 0.980 |
| L4 | default | Qwen3-4B | prompt | (1, 1024) | HB | 163.68 | 0.952 |
| L4 | default | Qwen3-4B | prompt | (1, 1024) | default vLLM | 172.03 | 1.000 |
| L4 | default | Qwen3-4B | prompt | (1, 2048) | batch-invariant vLLM, L4 tile table | 358.92 | 1.114 |
| L4 | default | Qwen3-4B | prompt | (1, 2048) | HB | 317.87 | 0.986 |
| L4 | default | Qwen3-4B | prompt | (1, 2048) | default vLLM | 322.24 | 1.000 |
| L4 | default | Qwen3-4B | prompt | (4, 1024) | batch-invariant vLLM, L4 tile table | 694.58 | 1.086 |
| L4 | default | Qwen3-4B | prompt | (4, 1024) | HB | 614.86 | 0.962 |
| L4 | default | Qwen3-4B | prompt | (4, 1024) | default vLLM | 639.39 | 1.000 |
| L4 | default | Qwen3-4B | prompt | (1, 4096) | batch-invariant vLLM, L4 tile table | 756.54 | 1.051 |
| L4 | default | Qwen3-4B | prompt | (1, 4096) | HB | 692.21 | 0.962 |
| L4 | default | Qwen3-4B | prompt | (1, 4096) | default vLLM | 719.81 | 1.000 |
| L4 | default | Qwen3-4B | next token | 1 | batch-invariant vLLM, L4 tile table | 43.73 | 1.314 |
| L4 | default | Qwen3-4B | next token | 1 | HB | 37.08 | 1.114 |
| L4 | default | Qwen3-4B | next token | 1 | default vLLM | 33.28 | 1.000 |
| L4 | default | Qwen3-4B | next token | 8 | batch-invariant vLLM, L4 tile table | 45.76 | 1.254 |
| L4 | default | Qwen3-4B | next token | 8 | HB | 40.52 | 1.111 |
| L4 | default | Qwen3-4B | next token | 8 | default vLLM | 36.48 | 1.000 |
| L4 | default | Qwen3-4B | next token | 32 | batch-invariant vLLM, L4 tile table | 52.89 | 1.117 |
| L4 | default | Qwen3-4B | next token | 32 | HB | 50.21 | 1.061 |
| L4 | default | Qwen3-4B | next token | 32 | default vLLM | 47.34 | 1.000 |
| L4 | default | Qwen3-4B | whole request | (1, 512) | batch-invariant vLLM, L4 tile table | 11294.40 | 1.314 |
| L4 | default | Qwen3-4B | whole request | (1, 512) | HB | 9558.30 | 1.112 |
| L4 | default | Qwen3-4B | whole request | (1, 512) | default vLLM | 8595.80 | 1.000 |
| L4 | default | Qwen3-4B | whole request | (1, 1024) | batch-invariant vLLM, L4 tile table | 11493.80 | 1.314 |
| L4 | default | Qwen3-4B | whole request | (1, 1024) | HB | 9726.10 | 1.112 |
| L4 | default | Qwen3-4B | whole request | (1, 1024) | default vLLM | 8745.80 | 1.000 |
| L4 | default | Qwen3-4B | whole request | (1, 2048) | batch-invariant vLLM, L4 tile table | 11954.30 | 1.320 |
| L4 | default | Qwen3-4B | whole request | (1, 2048) | HB | 10076.10 | 1.112 |
| L4 | default | Qwen3-4B | whole request | (1, 2048) | default vLLM | 9059.10 | 1.000 |
| L4 | default | Qwen3-4B | whole request | (1, 4096) | batch-invariant vLLM, L4 tile table | 12898.10 | 1.325 |
| L4 | default | Qwen3-4B | whole request | (1, 4096) | HB | 10818.30 | 1.112 |
| L4 | default | Qwen3-4B | whole request | (1, 4096) | default vLLM | 9731.50 | 1.000 |
| L4 | default | Qwen3-4B | whole request | (4, 4096) | batch-invariant vLLM, L4 tile table | 16428.10 | 1.179 |
| L4 | default | Qwen3-4B | whole request | (4, 4096) | HB | 15326.50 | 1.100 |
| L4 | default | Qwen3-4B | whole request | (4, 4096) | default vLLM | 13934.60 | 1.000 |
| L4 | default | Qwen3-4B | 128 mixed requests | 0 | batch-invariant vLLM, L4 tile table | 67361.00 | 1.102 |
| L4 | default | Qwen3-4B | 128 mixed requests | 0 | HB | 61939.00 | 1.013 |
| L4 | default | Qwen3-4B | 128 mixed requests | 0 | default vLLM | 61133.00 | 1.000 |
| L4 | 900 | Qwen3-4B | prompt | (1, 1024) | batch-invariant vLLM, L4 tile table | 198.02 | 1.010 |
| L4 | 900 | Qwen3-4B | prompt | (1, 1024) | HB | 199.43 | 1.017 |
| L4 | 900 | Qwen3-4B | prompt | (1, 1024) | default vLLM | 196.15 | 1.000 |
| L4 | 900 | Qwen3-4B | prompt | (1, 2048) | batch-invariant vLLM, L4 tile table | 403.39 | 1.042 |
| L4 | 900 | Qwen3-4B | prompt | (1, 2048) | HB | 397.79 | 1.028 |
| L4 | 900 | Qwen3-4B | prompt | (1, 2048) | default vLLM | 387.13 | 1.000 |
| L4 | 900 | Qwen3-4B | prompt | (4, 1024) | batch-invariant vLLM, L4 tile table | 767.72 | 1.033 |
| L4 | 900 | Qwen3-4B | prompt | (4, 1024) | HB | 777.50 | 1.047 |
| L4 | 900 | Qwen3-4B | prompt | (4, 1024) | default vLLM | 742.89 | 1.000 |
| L4 | 900 | Qwen3-4B | prompt | (1, 4096) | batch-invariant vLLM, L4 tile table | 856.12 | 1.024 |
| L4 | 900 | Qwen3-4B | prompt | (1, 4096) | HB | 855.09 | 1.022 |
| L4 | 900 | Qwen3-4B | prompt | (1, 4096) | default vLLM | 836.44 | 1.000 |
| L4 | 900 | Qwen3-4B | next token | 1 | batch-invariant vLLM, L4 tile table | 58.93 | 1.722 |
| L4 | 900 | Qwen3-4B | next token | 1 | HB | 39.04 | 1.141 |
| L4 | 900 | Qwen3-4B | next token | 1 | default vLLM | 34.23 | 1.000 |
| L4 | 900 | Qwen3-4B | next token | 8 | batch-invariant vLLM, L4 tile table | 59.19 | 1.546 |
| L4 | 900 | Qwen3-4B | next token | 8 | HB | 43.68 | 1.141 |
| L4 | 900 | Qwen3-4B | next token | 8 | default vLLM | 38.28 | 1.000 |
| L4 | 900 | Qwen3-4B | next token | 32 | batch-invariant vLLM, L4 tile table | 65.07 | 1.308 |
| L4 | 900 | Qwen3-4B | next token | 32 | HB | 53.25 | 1.071 |
| L4 | 900 | Qwen3-4B | next token | 32 | default vLLM | 49.73 | 1.000 |
| L4 | 900 | Qwen3-4B | whole request | (1, 512) | batch-invariant vLLM, L4 tile table | 15179.00 | 1.717 |
| L4 | 900 | Qwen3-4B | whole request | (1, 512) | HB | 10074.30 | 1.140 |
| L4 | 900 | Qwen3-4B | whole request | (1, 512) | default vLLM | 8840.40 | 1.000 |
| L4 | 900 | Qwen3-4B | whole request | (1, 1024) | batch-invariant vLLM, L4 tile table | 15539.00 | 1.719 |
| L4 | 900 | Qwen3-4B | whole request | (1, 1024) | HB | 10319.70 | 1.141 |
| L4 | 900 | Qwen3-4B | whole request | (1, 1024) | default vLLM | 9041.00 | 1.000 |
| L4 | 900 | Qwen3-4B | whole request | (1, 2048) | batch-invariant vLLM, L4 tile table | 16294.30 | 1.731 |
| L4 | 900 | Qwen3-4B | whole request | (1, 2048) | HB | 10830.20 | 1.151 |
| L4 | 900 | Qwen3-4B | whole request | (1, 2048) | default vLLM | 9411.20 | 1.000 |
| L4 | 900 | Qwen3-4B | whole request | (1, 4096) | batch-invariant vLLM, L4 tile table | 17847.90 | 1.764 |
| L4 | 900 | Qwen3-4B | whole request | (1, 4096) | HB | 11904.80 | 1.176 |
| L4 | 900 | Qwen3-4B | whole request | (1, 4096) | default vLLM | 10120.10 | 1.000 |
| L4 | 900 | Qwen3-4B | whole request | (4, 4096) | batch-invariant vLLM, L4 tile table | 20583.30 | 1.388 |
| L4 | 900 | Qwen3-4B | whole request | (4, 4096) | HB | 17335.50 | 1.169 |
| L4 | 900 | Qwen3-4B | whole request | (4, 4096) | default vLLM | 14829.30 | 1.000 |
| L4 | 900 | Qwen3-4B | 128 mixed requests | 0 | batch-invariant vLLM, L4 tile table | 78819.00 | 1.167 |
| L4 | 900 | Qwen3-4B | 128 mixed requests | 0 | HB | 69001.00 | 1.022 |
| L4 | 900 | Qwen3-4B | 128 mixed requests | 0 | default vLLM | 67514.00 | 1.000 |

| GPU | model | system | comparison | differ | of |
|---|---|---|---|---|---|
| A100 | Qwen3-1.7B | HB | generation (batch 32) against its own scoring pass (batch 4, other order) | 0 | 8192 |
| A100 | Qwen3-1.7B | HB | scoring pass, batch 4 against batch 1 | 0 | 8192 |
| A100 | Qwen3-1.7B | HB | generation, batch 32 against batch 4 | 0 | 32 |
| A100 | Qwen3-4B | HB | generation (batch 32) against its own scoring pass (batch 4, other order) | 0 | 8192 |
| A100 | Qwen3-4B | HB | scoring pass, batch 4 against batch 1 | 0 | 8192 |
| A100 | Qwen3-4B | HB | generation, batch 32 against batch 4 | 0 | 32 |
| A100 | Qwen3-1.7B | default vLLM | generation (batch 32) against its own scoring pass (batch 4, other order) | 6425 | 8192 |
| A100 | Qwen3-1.7B | default vLLM | scoring pass, batch 4 against batch 1 | 3241 | 8192 |
| A100 | Qwen3-1.7B | default vLLM | generation, batch 32 against batch 4 | 21 | 32 |
| A100 | Qwen3-4B | default vLLM | generation (batch 32) against its own scoring pass (batch 4, other order) | 6334 | 8192 |
| A100 | Qwen3-4B | default vLLM | scoring pass, batch 4 against batch 1 | 4664 | 8192 |
| A100 | Qwen3-4B | default vLLM | generation, batch 32 against batch 4 | 22 | 32 |
| A100 | Qwen3-1.7B | batch-invariant vLLM | generation (batch 32) against its own scoring pass (batch 4, other order) | 0 | 8192 |
| A100 | Qwen3-1.7B | batch-invariant vLLM | scoring pass, batch 4 against batch 1 | 0 | 8192 |
| A100 | Qwen3-1.7B | batch-invariant vLLM | generation, batch 32 against batch 4 | 0 | 32 |
| A100 | Qwen3-4B | batch-invariant vLLM | generation (batch 32) against its own scoring pass (batch 4, other order) | 0 | 8192 |
| A100 | Qwen3-4B | batch-invariant vLLM | scoring pass, batch 4 against batch 1 | 0 | 8192 |
| A100 | Qwen3-4B | batch-invariant vLLM | generation, batch 32 against batch 4 | 0 | 32 |
| A100 | Qwen3-1.7B | batch-invariant vLLM, L4 tile table | generation (batch 32) against its own scoring pass (batch 4, other order) | 0 | 8192 |
| A100 | Qwen3-1.7B | batch-invariant vLLM, L4 tile table | scoring pass, batch 4 against batch 1 | 0 | 8192 |
| A100 | Qwen3-1.7B | batch-invariant vLLM, L4 tile table | generation, batch 32 against batch 4 | 0 | 32 |
| A100 | Qwen3-1.7B | HB | generation (batch 32) against its own scoring pass (batch 4, other order) | 0 | 8192 |
| A100 | Qwen3-1.7B | HB | scoring pass, batch 4 against batch 1 | 0 | 8192 |
| A100 | Qwen3-1.7B | HB | generation, batch 32 against batch 4 | 0 | 32 |
| A100 | Qwen3-4B | batch-invariant vLLM, L4 tile table | generation (batch 32) against its own scoring pass (batch 4, other order) | 0 | 8192 |
| A100 | Qwen3-4B | batch-invariant vLLM, L4 tile table | scoring pass, batch 4 against batch 1 | 0 | 8192 |
| A100 | Qwen3-4B | batch-invariant vLLM, L4 tile table | generation, batch 32 against batch 4 | 0 | 32 |
| L4 | Qwen3-1.7B | batch-invariant vLLM, L4 tile table | generation (batch 32) against its own scoring pass (batch 4, other order) | 0 | 8192 |
| L4 | Qwen3-1.7B | batch-invariant vLLM, L4 tile table | scoring pass, batch 4 against batch 1 | 0 | 8192 |
| L4 | Qwen3-1.7B | batch-invariant vLLM, L4 tile table | generation, batch 32 against batch 4 | 0 | 32 |
| L4 | Qwen3-4B | batch-invariant vLLM, L4 tile table | generation (batch 32) against its own scoring pass (batch 4, other order) | 0 | 8192 |
| L4 | Qwen3-4B | batch-invariant vLLM, L4 tile table | scoring pass, batch 4 against batch 1 | 0 | 8192 |
| L4 | Qwen3-4B | batch-invariant vLLM, L4 tile table | generation, batch 32 against batch 4 | 0 | 32 |
| L4 | Qwen3-1.7B | HB | generation (batch 32) against its own scoring pass (batch 4, other order) | 0 | 8192 |
| L4 | Qwen3-1.7B | HB | scoring pass, batch 4 against batch 1 | 0 | 8192 |
| L4 | Qwen3-1.7B | HB | generation, batch 32 against batch 4 | 0 | 32 |
| L4 | Qwen3-4B | HB | generation (batch 32) against its own scoring pass (batch 4, other order) | 0 | 8192 |
| L4 | Qwen3-4B | HB | scoring pass, batch 4 against batch 1 | 0 | 8192 |
| L4 | Qwen3-4B | HB | generation, batch 32 against batch 4 | 0 | 32 |
| L4 | Qwen3-1.7B | default vLLM | generation (batch 32) against its own scoring pass (batch 4, other order) | 6477 | 8192 |
| L4 | Qwen3-1.7B | default vLLM | scoring pass, batch 4 against batch 1 | 5304 | 8192 |
| L4 | Qwen3-1.7B | default vLLM | generation, batch 32 against batch 4 | 22 | 32 |
| L4 | Qwen3-4B | default vLLM | generation (batch 32) against its own scoring pass (batch 4, other order) | 6600 | 8192 |
| L4 | Qwen3-4B | default vLLM | scoring pass, batch 4 against batch 1 | 4960 | 8192 |
| L4 | Qwen3-4B | default vLLM | generation, batch 32 against batch 4 | 24 | 32 |
