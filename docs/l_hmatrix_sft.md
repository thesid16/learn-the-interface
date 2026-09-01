# LoRA-SFT × L_hmatrix — does training beat few-shot? (n=5, decode-deterministic)

**Date:** 2026-07-16 · base **Qwen2.5-Coder-32B**, **bf16** (option a — no bnb kernel in the decode
path → deterministic argmax) · 5 training seeds · 150 SFT steps · scored on test_id stratified by
width via the matrix expander · truncation kept a **distinct verdict** from wrong-matrix.

L_hmatrix has **no intrinsic token wall** (141–1,161 tokens ≪ 4,096), so its empty trained-cell could
only be excused by "untrained". So we trained it — rigorously — to see if training actually helps.

## Result — it does NOT reliably beat the few-shot baseline

| seed | pass | truncated | L2_fail (wrong matrix) | malformed |
|--:|--:|--:|--:|--:|
| 0 | 0.583 | 0.00 | 0.42 | 0.00 |
| 1 | 0.250 | 0.00 | 0.42 | 0.33 |
| 2 | 0.083 | 0.58 | 0.33 | 0.00 |
| 3 | 0.000 | 0.25 | 0.00 | 0.75 |
| 4 | 0.000 | 0.50 | 0.17 | 0.33 |

**pass = [0.58, 0.25, 0.08, 0.00, 0.00] → mean 0.18 ± 0.22 (std).**
**mean − 1 std = −0.04. Few-shot baseline = 0.17. Above baseline by >1 std? NO.**

The mean (0.183) is **statistically indistinguishable** from the few-shot baseline (0.17). Two of five
seeds **completely fail** (0.00), dominated by malformed H-matrices and deterministic rambling.

## What this corrects, and why it's the stronger answer

An earlier **single run reported 0.46 (and one lucky run hit 0.75)** — those were **high-variance draws
from a seed distribution that also contains total failures**. With n=5 and the decode nondeterminism
removed, the truth is that **LoRA-SFT does not reliably learn L_hmatrix at this budget.**

Crucially, the decode fix worked as intended and *isolates* the finding: seeds 0–1 have **zero
truncation** (deterministic bf16 — no repetition-loop cascade), so their failures are genuine
**wrong-matrix / malformed** outputs, not decoding noise. Seeds 2–4 still truncate — but now
*deterministically*, because those adapters genuinely never learned to emit a compact matrix and stop.
The variance is real **training-seed variance**, not a kernel artifact.

**This answers the reviewer more strongly than "training fixes it" would have.** The L_hmatrix cell is
low **not** because it was untrained — we trained it five times — but because **emitting the exact
Hsiao H-matrix is a genuinely hard target that LoRA-SFT does not reliably acquire.** Its poor score is
a real property of the representation, not an experimental omission.

## Placement in the ladder

This sharpens the thesis rather than weakening it. Under matched training (LoRA-SFT):

| representation | LoRA-SFT test_id | learnable? |
|---|--:|---|
| **L_cfg** (8-field config) | **1.00** | yes, robustly (every regime → ~1.0) |
| L_hmatrix (config + H-matrix) | **0.18 ± 0.22** | **no** — indistinguishable from few-shot |
| L_param / L_raw | ~0.17 | no (token wall + verbosity) |

Only the representation that **abstracts the matrix away** (`L_cfg`) is reliably learnable. The moment
the model must emit the matrix itself (`L_hmatrix`) or the RTL (`L_param`/`L_raw`), training does not
save it. *Learn the interface, not the implementation* — now shown to hold even when the implementation
is compact enough to fit the budget.

Records: `results/rtlgen/rtl_hmatrix_sft5.jsonl` (60 = 5 seeds × 12), raw `l_hmatrix_sft5_raw.log`.

## L3 re-score (2026-07-19) — the primary metric makes it sharper still

The table above is **L2** (behaves-as-SECDED against the model's *own* emitted matrix). Re-scored by
**L3 formal equivalence to the reference** (yosys miter+SAT; `results/rtlgen_l3/`, n=5, bf16):

**L3 = 0.00 on every seed (per-seed [0,0,0,0,0]).** Investigated directly
(`l_hmatrix_l3_investigation.md`): checked reference-independently by exhaustive fault injection,
**0/60** emitted matrices is a valid SECDED code of any dimension. The model does not emit
valid-but-different codes — it emits **malformed** ones: it over-generates the column list, giving
r ≈ 26–181 check bits where 5–9 are required (e.g. **111 check bits for 8 data bits**), often with
even-weight or duplicate columns, so single-bit errors are mis-corrected. **Correction:** the L2
mean reported above (0.18, and 0.37 on the re-run) is *not* a meaningful "valid SECDED" rate — for
L\_hmatrix the L2 testbench is built from the model's **own** emitted matrix (a near-tautology) and
passed 22 matrices that fail independent fault injection. The honest metric is direct fault injection
(or L3): both give 0.00.

**Answer to "does it clear the 0.17 few-shot baseline?" — No, it is *below* it.** Few-shot L\_hmatrix
also scores 0.17 by L3, but only by verbatim-copying the demo at the demo width (bits=8); LoRA-SFT,
asked to *generate* the matrix, produces non-reference matrices and scores 0.00. Neither reproduces
the reference; only **L\_cfg** (the oracle emits the matrix) reaches L3 = 1.00. The representation,
not training, is what puts the exact reference within reach — even with no token wall to blame.
