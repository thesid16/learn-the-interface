# Investigation: is LoRA-SFT × L_hmatrix L3=0.00 real, or a too-strict metric?

**Date:** 2026-07-19 · prompted by the (correct) worry that a strict "equivalence to OUR
reference matrix" could mark **valid-but-permuted** SECDED codes wrong. Checked directly, against
the saved model outputs (`results/rtlgen_l3/rtl_hmatrix_sft_seed*_l3.jsonl`), independent of the
reference.

## Method

For all **60** LoRA-SFT × L_hmatrix records (5 seeds × 12 widths), I parsed the emitted `h_columns`
with the harness's exact parser and ran **exhaustive fault injection using the oracle's own decoder**
(`HMatrix.decode`): every single-bit error must be corrected *and recover the original data*, every
sampled double-bit error must be flagged (not silently corrected). This is a reference-independent
"is it a valid SECDED code at all?" test. I also recorded each matrix's dimensions vs the required
minimal `r`, and whether its column set is a permutation of the reference.

## Findings

**(1) Are the emitted matrices valid SECDED codes for their params? NO — 0 of 60.**

| outcome (direct fault injection) | count |
|---|--:|
| truncated (ran over the token budget) | 13 |
| **INVALID (fails fault injection)** | **47** |
| valid SECDED, correct dimensions | 0 |
| valid SECDED, over-provisioned dimensions | 0 |

Every non-truncated output is malformed. The dominant failure is **grossly wrong dimensions**: the
model emits a runaway `h_columns` list (n = 58–280 entries) giving **r ≈ 26–181 check bits** where
the task needs **5–9** (e.g. k=8 → the model emits 111 check bits, not 5). Many also violate the
Hsiao **odd-weight** invariant or contain **duplicate columns**, so single-bit errors are either
mis-corrected (wrong data recovered) or misread as double-errors. These are not codes.

**(2) Does L3 fail because the matrix is wrong, or because it differs from OUR reference by a
correctness-preserving permutation? Genuinely wrong.**

None of the 60 is a permutation/relabeling of the reference — they have the wrong column *count*, let
alone the wrong columns. There is no valid-but-permuted case to rescue. L3's 0.00 is corroborated by
the reference-independent metric: **"accept any matrix whose encoder+decoder pass exhaustive fault
injection" also gives 0/60.** The 0.00 is not an artifact of a too-strict metric; the model never
emits a valid parity matrix.

## Correction to earlier reporting (this matters)

The prior write-up said the model emits *"self-consistent but non-reference matrices … that pass a
behavioural SECDED test against their own matrix (≈0.37 at L2)."* **That was wrong**, in the specific
way this investigation was meant to catch:

- They are **not valid-but-non-reference** codes; they are **malformed** (wrong dimensions, fail
  fault injection). "Wrong shape" is a weaker and more honest claim than "a different valid code."
- The **"L2 = 0.37 self-consistency" number is unreliable and should not be cited.** For the
  L_hmatrix rung, the L2 testbench is rendered from the *model's own* emitted matrix
  (`verify_secded_rtl(enc, dec, h_model)` with `h_model` = the model's H), so it checks the RTL
  against a testbench derived from the same H — a near-tautology that **passed 22 matrices that fail
  independent fault injection.** (For L_raw/L_param, L2 uses the *golden* H, so those L2 numbers are
  sound; only the L_hmatrix L2 is tautological.)

## Verdict

Keep **L3 = 0.00** for LoRA-SFT × L_hmatrix — it is real and metric-robust (L3-vs-reference *and*
any-valid-SECDED both give 0.00). Report the **reason honestly**: at 150 SFT steps, the model does
not learn to emit a correctly-dimensioned parity matrix at all; it over-generates the column list
into invalid, over-provisioned garbage. The thesis is unchanged and, if anything, cleaner — *even a
compact representation with no length wall, training does not make the model emit a valid matrix;
only L_cfg, where the oracle emits the matrix, reaches 1.00* — but the mechanism is "can't emit a
valid matrix," not "emits a valid but different one." The `L2 = 0.37` figure is dropped.
