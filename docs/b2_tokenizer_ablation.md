# B2 — tokenizer ablation: generic BPE vs Verilog-aware BPE (tokens per design)

Deterministic proxies (P2.7). A domain BPE learns bit-selects/keywords/operators as single tokens;
the effect is largest on the operator-heavy flat `L_raw`, exactly where the output-token wall bites.

| bits | L_raw generic | L_raw v-aware | **saving** | L_param g | L_param v | L_cfg g | L_cfg v |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 8 | 1506 | 877 | **1.72x** | 1264 | 977 | 69 | 56 |
| 32 | 3164 | 1673 | **1.89x** | 1356 | 1039 | 69 | 56 |
| 64 | 5589 | 2771 | **2.02x** | 1500 | 1135 | 69 | 56 |
| 128 | 10830 | 5117 | **2.12x** | 1820 | 1349 | 69 | 56 |
| 257 | 20804 | 9649 | **2.16x** | 2656 | 1907 | 69 | 56 |
| 512 | 44264 | 19849 | **2.23x** | 4060 | 2841 | 69 | 56 |

At bits=512 the Verilog-aware tokenizer cuts flat `L_raw` from 44264 to 19849 tokens (2.23x) — it moves both accuracy
(fewer tokens to get right) and inference energy (fewer tokens to emit), and it shifts the L_raw
feasibility wall out by the same factor. L_cfg is already ~1 line, so the tokenizer barely matters there.
