"""Underspecification set (P2.5).

Drop 1-3 fields from a config; the model must then either ask for them or apply the
documented default. Each example carries the given (partial) fields, the missing fields,
and the full config as the answer. Deterministic per (config, seed).
"""

from __future__ import annotations

import random
from typing import Any

from ecc_gen.spec import EccConfig, config_sha

# Fields that may be omitted (words/bits/mem_type are usually load-bearing but still droppable).
DROPPABLE = (
    "words", "bits", "mem_type", "architecture",
    "debug", "diagnostic", "ecc_bypass", "executable",
)


def underspecify(cfg: EccConfig, n_drop: int, variant: int = 0) -> dict[str, Any]:
    if not 1 <= n_drop <= 3:
        raise ValueError("n_drop must be 1..3")
    rng = random.Random(int(config_sha(cfg)[8:16], 16) ^ (variant << 4) ^ n_drop)
    dropped = sorted(rng.sample(DROPPABLE, n_drop))
    full = cfg.model_dump()
    given = {k: v for k, v in full.items() if k not in dropped}
    return {"given": given, "missing": dropped, "answer": full}
