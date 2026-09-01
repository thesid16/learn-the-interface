# Track A — the remaining adaptation regimes (A4 full-SFT, A5 CPT→SFT, A6 verifier-RL)

**Date:** 2026-07-15 · base **Qwen2.5-Coder-1.5B-Instruct** · representation `L_cfg` · aicoe.

| regime | split | config_exact | legal | J/design | train |
|---|---|--:|--:|--:|---|
| **A4** full-parameter SFT (bf16) | test_id | 0.975 | 1.000 | 130 | 60 s / 19 kJ |
| | test_ood_width | 1.000 | 1.000 | 141 | |
| **A5** CPT → SFT (4-bit) | test_id | 1.000 | 1.000 | 288 | CPT 97 s + SFT 67 s |
| | test_ood_width | 1.000 | 1.000 | 302 | |
| **A6** verifier-guided RL (4-bit) | test_id | 1.000 | 1.000 | 285 | 781 s / 183 kJ |
| | test_ood_width | 0.975 | 1.000 | 298 | |

## A6 is the headline — verifier-guided RL bootstraps from the oracle alone

Rejection-sampling FT with the oracle as the only reward (no labels beyond the spec):

| round | mean reward | solved | winners kept |
|--:|--:|--:|--:|
| 0 | 0.576 | 0.250 | 32 / 128 |
| 1 | 0.953 | 0.906 | 116 / 128 |
| 2 | 1.000 | **1.000** | 128 / 128 |

The model climbs **25% → 91% → 100% solved** in three rounds — it teaches itself to emit configs that
*pass* ecc-bench, ground truth supplied entirely by the generator/verifier. This is the row the plan
called the differentiator; almost no RTL-LLM work has a perfect, free reward, and here it delivers.

## What the regime axis says

1. **Regime barely moves accuracy once the representation is `L_cfg`.** Full-SFT, CPT→SFT, verifier-RL,
   and LoRA (A3) all land at **config_exact 0.97–1.00** — a 1.5B model saturates the config task under
   any adaptation. The representation, not the training regime, is what determines correctness (the
   thesis).
2. **Energy separates them, and 4-bit is not free at inference.** A4 in bf16 is ~130 J/design; A5/A6 in
   4-bit are ~290 (nf4 dequant is slower per token). Both are **24–53× the from-scratch 10M** (5.5 J) —
   the 1.5B buys the last ~0.1 of accuracy at one-to-two orders more energy.
3. **CPT (A5) gives no accuracy edge here** — seeing RTL first doesn't help emit the 8-field config,
   because the config never contains RTL. An honest negative for "domain-adapt first" on this task.

## Placement

On the F3 Pareto these three sit at 0.97–1.00 accuracy, 130–290 J/design — above the 10M in accuracy,
far to its right in energy. The frontier knee is still the **9.6M from-scratch `L_cfg`** model
(0.887 @ 5 J). Regimes A3–A6 confirm that the ceiling they reach (1.0) costs 24–170× the energy, and
that verifier-RL reaches it from the oracle alone. `scripts/plot_f3.py`, `docs/T2_master.md`.
