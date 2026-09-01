# Leakage report (RQ4) — config-hash intersection + MinHash near-duplicate rate

**Date:** 2026-07-19 · `ecc-data leakage` · splits from `configs/splits.lock` (frozen, verified) ·
MinHash (64 hashes, 5-shingles) on the **L_raw output text** · near-dup threshold **0.8**.

The science-track splits are **width-disjoint**: a config's data width never appears in more than one
split. This kills *exact* leakage (a held-out design's encoder file is never in train) — but the
generator emits **templated** RTL, so the honest question is whether train and test are
*content*-disjoint, not just config-disjoint. MinHash near-duplicate rate answers it.

## Result (N = 6000 train, ≤ 6000 per test split; N=2000 in parentheses)

| split | config-hash ∩ train | near-dup rate |
|---|--:|--:|
| test_id         | **0** | 0.652 (0.527) |
| test_illegal    | **0** | 0.946 (0.850) |
| test_ood_combo  | **0** | 1.000 (0.998) |
| test_ood_width  | **0** | 1.000 (1.000) |
| val             | **0** | 1.000 (0.997) |

The low end (`test_id`) rises with corpus size (0.527 at N=2000 → 0.652 at N=6000) while the other
splits saturate at 1.00 — larger scale *strengthens* the finding.

**config-hash intersection with train is empty on every split** — zero exact leakage, by
construction of the width-disjoint protocol.

**Near-duplicate rate is 0.53–1.00.** Despite zero exact overlap, 53–100% of held-out designs have a
MinHash near-duplicate in train. `test_ood_width` = **1.00**: every unseen-width design is a near-dup
of something trained on, because the flat RTL is dominated by boilerplate (module skeleton, port
lists, the XOR-reduction scaffold) that is near-identical across widths. `test_id` is lowest (0.53)
because in-distribution widths still differ enough in their expanded XOR terms to fall below threshold
more often.

## Why this matters (and why it is reported, not hidden)

1. **Config-disjoint ≠ content-disjoint.** A benchmark that splits by config hash alone would look
   clean (∩ = 0) while train and test share most of their tokens. The width-disjoint protocol is
   necessary but *not sufficient*; the near-dup rate is the number that exposes the residual overlap.
2. **It bounds what "generalization" can mean here.** On `test_ood_width`, near-dup = 1.00, so a model
   that merely reproduces boilerplate scores well without generalizing. This is exactly why the paper
   scores by **L3 formal equivalence to the reference**, not text overlap, and why the headline claim
   is about the *interface* (L_cfg), where the near-dup trap does not apply (config text is 69 tokens,
   not templated RTL).

## Scale

Run at N = 2000 train / ≤ 2000 per split (the MinHash near-dup is O(train × test); ~15 min at this
scale). Near-dup rates already near-saturate (val/combo/ood_width ≈ 1.0), so a larger corpus only
raises the low end (`test_id`) — the finding is scale-robust, not an artifact of N. Recorded in
`RESULTS.lock` as `RQ4.near_dup_range`.
