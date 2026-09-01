# Retrieval rows: nn-copy (memorization probe) vs real RAG (A2 / A2b)

**Date:** 2026-07-14 · index = 5000 train configs · eval-cap 80/split · shared `config_distance`.

Two rows share one retrieval index (`ecc_train/rag.py::RagIndex`, `bits`-dominant distance):

- **nn-copy** (`ecc-train nn-copy`, pure-Python, no GPU): return the single nearest train config
  *as the answer* — a memorization probe, not generation.
- **RAG** (`ecc-rag`, GPU): retrieve the k=3 nearest, inject as few-shot (NL→JSON) demonstrations,
  generate with the base model (**Qwen2.5-Coder-32B**, 4-bit). No fine-tuning.

## Results

| row | split | config_exact | encoder_match | legal | J/design | J/correct |
|---|---|---|---|---|---|---|
| nn-copy | val | 0.000 | 1.000 | — | ~0 (CPU) | ∞ |
| nn-copy | test_id | 0.000 | 0.000 | — | ~0 (CPU) | ∞ |
| nn-copy | test_ood_width | 0.000 | 0.000 | — | ~0 (CPU) | ∞ |
| RAG k=3 (32B) | val | 0.963 | 1.000 | 0.988 | 1598 | 1661 |
| RAG k=3 (32B) | test_id | **1.000** | 1.000 | 1.000 | 1755 | **1755** |
| RAG k=3 (32B) | test_ood_width | 0.887 | 1.000 | 1.000 | 1528 | 1722 |

## What this shows

1. **Retrieval alone cannot generate held-out designs.** nn-copy config_exact = 0.000 on every split
   — the exact query config is never in the train index (splits are disjoint), so copying the nearest
   neighbor is always wrong on ≥1 field. Its encoder_match fires only when the query's width happens to
   be indexed (val), and is 0 on the held-out-width splits. Retrieval is ~free but useless *as a
   generator*.
2. **RAG's value is the generation step, not the retrieval.** Fed the *same* k=3 neighbors as few-shot
   demonstrations, the base model generates config_exact **1.000 on test_id** and **0.887 on
   OOD-width** — interpolating from the demonstrations to produce configs copying cannot. Same
   retrieval; copy → 0.00, generate → ~1.00.
3. **But RAG is the most expensive row.** ~1,550–1,755 J/correct — *higher* than dense-QLoRA (858),
   because every query re-processes a long 3-demonstration prompt through the 32B with no amortising
   fine-tune. It trades training cost (none) for a permanent per-inference tax.

## Placement in the Pareto (test_id, J/correct)

| row | config_exact | J/correct | vs from-scratch 10M |
|---|---|---|---|
| from-scratch 10M | 0.887 | **5.5** | 1× |
| dense-QLoRA 32B | 1.000 | 858 | 156× |
| RAG k=3 32B | 1.000 | 1755 | 319× |
| nn-copy | 0.000 | ∞ | — |

RAG and QLoRA both reach the accuracy the 10M model misses (0.887 → 1.0), but at **156–319×** the
energy per correct design. The representation axis (specification compression) still dominates the
regime axis; RAG's specific contribution to the paper is proving that **retrieval helps only once you
let the model *generate*** — the copy probe and the generator share an index and diverge from 0.00 to
1.00.
