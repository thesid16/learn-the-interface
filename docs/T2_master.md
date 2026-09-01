# T2 (master) — regime x representation, correctness @ J/design (test_id)

| regime \ repr | L_raw | L_param | L_hmatrix | L_cfg |
|---|---|---|---|---|
| few-shot | 0.17@114235J | 0.17@128305J | 0.17@90698J | 0.83@1580J |
| nn-copy | — | — | — | 0.00@0J |
| RAG | — | — | — | 1.00@1755J |
| LoRA-SFT | — | — | 0.00 (L3) | 1.00@858J |
| full-SFT | — | — | — | 0.97@130J |
| CPT-SFT | — | — | — | 1.00@288J |
| verifier-RL | — | — | — | 1.00@285J |
| from-scratch | — | — | — | 0.90@10J |

All 4 rungs run for the few-shot regime (the token-wall study); all 8 regimes at L_cfg. `—` cells are intentionally not run — you do not fine-tune a model to emit 44k tokens of flat RTL; that infeasibility is the finding.

**L3 re-score (2026-07-19, primary metric = formal equivalence to the reference; results/rtlgen_l3/).**
The RTL cells are now L3-scored (yosys miter+SAT), not L2:
- **few-shot L_raw/L_param/L_hmatrix = 0.17 (L3 == L2).** Both passes are at bits=8, where the model verbatim-copies the 1-shot demo (= the reference) → clean SAT-proved equivalence. A demo-echo, not generalization.
- **LoRA-SFT L_hmatrix = 0.00 (L3), all 5 seeds — verified reference-independently.** By direct exhaustive fault injection, **0/60** emitted matrices is a valid SECDED code of any dimension: the model over-generates the column list (r ≈ 26–181 check bits vs the 5–9 required, e.g. 111 for 8 data bits), often even-weight/duplicate columns → single errors mis-corrected. Not "valid-but-non-reference" — malformed. The earlier "L2 ≈ 0.37 self-consistency" is **retracted** (L2 for this rung is tautological: testbench built from the model's own H; it passed 22 invalid matrices). Below the 0.17 few-shot L3 baseline. See `l_hmatrix_l3_investigation.md`.
- L_cfg column = config-exact = L3 (trivial equivalence; oracle expands the config).

The point: only L_cfg (oracle emits the matrix) reaches L3=1.00; asked to emit the matrix or the RTL, neither few-shot nor LoRA-SFT produces a valid one. Figure: `f3_pareto.pdf`.
