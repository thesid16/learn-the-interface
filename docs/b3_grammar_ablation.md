# B3 — grammar-constrained vs unconstrained decoding (ablation)

**Date:** 2026-07-15 · 10M from-scratch seq2seq · 5000 steps · identical model (seed 0), decode toggled.

| decode | split | config_exact | legal | J/design |
|---|---|--:|--:|--:|
| grammar-constrained | val | 1.000 | 1.000 | 5.67 |
| | test_id | 0.988 | 1.000 | 5.03 |
| | test_ood_width | 0.713 | 1.000 | 5.39 |
| unconstrained (free) | val | 1.000 | 1.000 | 5.29 |
| | test_id | 1.000 | 1.000 | 4.86 |
| | test_ood_width | 0.713 | 1.000 | 5.00 |

## Finding

For a well-trained model the two are **equivalent on accuracy** (config_exact ~0.99 test_id, 0.713
OOD-width both ways) and — the load-bearing point — **legal = 1.000 either way**. The 10M model has
internalised the output grammar so completely that free decoding never emits a malformed config, so the
constraint has nothing to fix. Its value is therefore a **guarantee, not an accuracy lever**: it makes
validity a hard property (worth it under distribution shift, a smaller training budget, or when a single
malformed byte is unacceptable — e.g. the RTL rows), but it does not raise accuracy on this task at this
budget. An honest negative: the model learned the rules rather than being propped up by the decoder.
