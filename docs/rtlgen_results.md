# L_raw / L_param / L_cfg model rows — the output-token wall (RQ5)

**Date:** 2026-07-15 · aicoe `bullitt` · cap = 4096 output tokens · widths {8,32,64,128,257,512} ·
2 configs/width · scored by ecc-bench **L0 (verilator) / L1 (iverilog) / L2 (fault-injection)**.
Models: **Qwen2.5-Coder-32B** (dense, 4-bit) and **Qwen3-Coder-30B-A3B** (MoE, 4-bit).

**Load-bearing rule:** a generation that hits the 4096-token cap is verdict **TRUNCATED**, judged
*before* correctness and never counted as "incorrect". "Ran out of output budget" = the
representation structurally cannot express this design within the cap — that is the finding.

## 1. Feasibility — the wall is intrinsic (reference token counts vs cap)

Independent of any model: the max width whose *golden* output fits the budget.

| output cap | L_cfg | L_param | **L_raw** |
|---|---|---|---|
| 2048 | 512 | 128 | **8** |
| **4096** | **512** | **512** | **32** |
| 8192 | 512 | 512 | **64** |

L_raw is 1,506 tokens at bits=8 but **44,264 at bits=512**. At a 4096 cap, **flat generation is
impossible above bits=32** — no model, however good, can emit it.

## 2. T2 — regime × representation (empirical, L0–L2 scored)

| model | repr | n | %pass | %trunc | %L1_fail | %malf | mean J | max✓ width |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| dense-32B | L_cfg | 12 | **83** | 0 | 0 | 0 | **1,580** | 257 |
| dense-32B | L_param | 12 | 17 | 83 | 0 | 0 | 128,305 | 8 |
| dense-32B | L_raw | 12 | 17 | 50 | 8 | 0 | 114,235 | 8 |
| MoE-30B-A3B | L_cfg | 12 | **83** | 0 | 0 | 0 | **518** | 257 |
| MoE-30B-A3B | L_param | 12 | 17 | 83 | 0 | 0 | 89,004 | 8 |
| MoE-30B-A3B | L_raw | 12 | 17 | 83 | 0 | 0 | 87,167 | 8 |

## 3. What the rows say

1. **Only L_cfg is robust.** 83% pass across all widths (fails only at bits=512, where both models
   mis-emit the config), **0% truncation**, at **~0.5–1.6 kJ/design**. It is the one representation the
   model cannot overrun — it is too short to hit the wall.
2. **L_raw hits the wall exactly as predicted.** Correct at bits=8; at bits=32 the dense model
   *finishes but is wrong* (L2_fail); at bits≥64 it **truncates**. The MoE truncates even at bits=32.
3. **L_param's compactness is theoretical, not realized.** Its golden form fits the cap at every width
   (≤4,060 tokens), yet both models **truncate at bits≥32** (83%): asked for parameterised Verilog,
   the instruct models do not emit concise generate-loop code for an arbitrary width — they expand /
   ramble to the cap. So L_param inherits the wall *in practice* despite avoiding it *in principle*.
4. **Truncation is a distinct outcome, and it is the majority one.** For L_raw/L_param, 50–83% of
   generations produce **no answer** (over budget) — categorically different from a wrong answer. F6
   plots these as X's in the over-budget zone, never at correctness 0.
5. **Energy makes the wall expensive.** A truncated L_raw/L_param generation burns the *full* 4,096
   tokens on a 30–32B model — **~90–128 kJ each**, vs **~0.5–1.6 kJ** for an L_cfg design. L_cfg is
   **~70–250× cheaper per design**, before it is even more correct.

## 4. Max width at which raw generation is even attemptable (cap = 4096)

| | L_cfg | L_param | L_raw |
|---|---|---|---|
| **attemptable** (golden fits budget) | 512 | 512 | **32** |
| **empirically correct** (model gets it right) | 257 | 8 | **8** |

The gap between the two columns is the model failing *below* the wall (L_raw wrong at 32; L_param
never concise). The gap to the wall itself (L_raw: correct→8, attemptable→32, then a hard ceiling) is
RQ5: past bits=32 the flat representation is not "hard", it is **infeasible**.

## 5. Placement in the paper

This closes the top of the representation ladder against the bottom. The same models that **cannot**
generate correct wide RTL (L_raw/L_param: 17% pass, dominated by truncation, ~100 kJ/design) hit
**83%** at **~1 kJ** when they emit the 69-token **config** instead — and the 9.6M from-scratch L_cfg
model does better still (config_exact 0.89 at 5.5 J/correct, `docs/rq5_scratch2_scaling.md`). *How
little RTL does the model need to write?* — as little as possible; the output wall makes "write the
Verilog" not merely worse but, past a modest width, impossible.

Figure: `results/rtlgen/f6_token_wall.pdf` (F6). Raw records: `results/rtlgen/rtl_{dense,moe}.jsonl`.

## L_hmatrix (rung 3) — completes the 4-rung ladder

Added the H-matrix rung (config + `h_columns` → matrix expander rebuilds `HMatrix(k,r,columns)` →
renders RTL, verified against the emitted matrix). Few-shot dense-32B, same widths/cap:

| repr | %pass | %trunc | %malf | mean J | max✓ width |
|---|--:|--:|--:|--:|--:|
| L_hmatrix | 17 | 58 | 8 | 90,698 | 8 |

L_hmatrix is **compact** (141–1,161 tokens — never over budget by construction) yet lands at the same
**17% pass** as L_param and L_raw, for two compounding reasons: (1) like L_param, the model does not
emit it *concisely* for an arbitrary width — it rambles past the 4096 cap and **truncates** (58%); and
(2) where it does finish, it must reproduce the **exact Hsiao H-matrix**, which it manages only at the
trivial bits=8 (elsewhere L2_fail / malformed). So the middle rungs avoid the *intrinsic* token wall
but inherit it in practice, and add a correctness wall of their own.

**The 4-rung result is unambiguous: only `L_cfg` (83%) is tractable; every representation closer to
RTL — `L_hmatrix`, `L_param`, `L_raw` — collapses to ~17%.** The representation axis, not the model,
decides the outcome. That is the paper's spine, now measured end to end.
