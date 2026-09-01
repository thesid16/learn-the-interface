"""Config sampler (P2.1).

The golden generator accepts arbitrary widths/depths (``bits`` in [8,1024], ``words`` in
[16,65536]) with no power-of-two requirement — a free, effectively-infinite, perfectly
labelled data source. Sampling is deterministic (seeded), rejects illegal configs, and can
include/exclude an option combination (used by the width-disjoint split protocol).
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

from ecc_gen.spec import EccConfig, ParamSpace, config_sha, is_legal


def _matches(cfg: EccConfig, combo: Mapping[str, Any]) -> bool:
    return all(getattr(cfg, field) == value for field, value in combo.items())


def _draw(rng: random.Random, space: ParamSpace, bits: int, words: int) -> EccConfig:
    values: dict[str, Any] = {
        "words": words,
        "bits": bits,
        "mem_type": rng.choice(space.enum_values("mem_type")),
        "architecture": rng.choice(space.enum_values("architecture")),
    }
    for flag in space.bool_params:
        values[flag] = rng.random() < 0.5
    return EccConfig(**values)


def sample_configs(
    space: ParamSpace,
    *,
    n: int,
    seed: int,
    bits_pool: Sequence[int],
    words_range: tuple[int, int],
    seen: set[str] | None = None,
    exclude_combo: Mapping[str, Any] | None = None,
    require_combo: Mapping[str, Any] | None = None,
) -> list[EccConfig]:
    """Draw ``n`` distinct legal configs (by config_sha), stratified across ``bits_pool``."""
    rng = random.Random(seed)
    wlo, whi = words_range
    seen_shas = set(seen) if seen else set()
    out: list[EccConfig] = []
    limit = n * 200 + 1000
    tries = 0
    while len(out) < n and tries < limit:
        tries += 1
        cfg = _draw(rng, space, rng.choice(bits_pool), rng.randint(wlo, whi))
        if not is_legal(cfg, space):
            continue
        if exclude_combo is not None and _matches(cfg, exclude_combo):
            continue
        if require_combo is not None and not _matches(cfg, require_combo):
            continue
        sha = config_sha(cfg)
        if sha in seen_shas:
            continue
        seen_shas.add(sha)
        out.append(cfg)
    return out


def sample_illegal(
    space: ParamSpace,
    *,
    n: int,
    seed: int,
    bits_pool: Sequence[int],
    words_range: tuple[int, int],
) -> list[EccConfig]:
    """Draw ``n`` distinct *illegal* configs (bw_wait on a non-SP memory → violates R2)."""
    rng = random.Random(seed)
    wlo, whi = words_range
    non_sp = [m for m in space.enum_values("mem_type") if m != "SP"]
    seen_shas: set[str] = set()
    out: list[EccConfig] = []
    limit = n * 200 + 1000
    tries = 0
    while len(out) < n and tries < limit:
        tries += 1
        values: dict[str, Any] = {
            "words": rng.randint(wlo, whi),
            "bits": rng.choice(bits_pool),
            "mem_type": rng.choice(non_sp),
            "architecture": "bw_wait",
        }
        for flag in space.bool_params:
            values[flag] = rng.random() < 0.5
        cfg = EccConfig(**values)
        if is_legal(cfg, space):  # defensive: must be illegal
            continue
        sha = config_sha(cfg)
        if sha in seen_shas:
            continue
        seen_shas.add(sha)
        out.append(cfg)
    return out
