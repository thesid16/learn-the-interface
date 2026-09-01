"""Retrieval index over train configs by parameter distance — shared infra for two rows:

  * **nn-copy** (``ecc-train nn-copy``): return the single nearest config *as the answer*. A pure
    memorization probe — no model, no generation. Brutally strong when widths overlap, and wrong on
    the width-disjoint splits (the nearest train config is a different width, so its encoder is
    simply wrong). Quantifying that gap is the point.
  * **RAG** (``ecc-rag``): retrieve the k nearest and inject them as few-shot demonstrations for the
    base model to generate from — a real retrieval-augmented generator, not a copy.
"""

from __future__ import annotations

from dataclasses import dataclass

from ecc_gen.spec import EccConfig

FIELDS = (
    "words", "bits", "mem_type", "debug",
    "diagnostic", "architecture", "ecc_bypass", "executable",
)


def config_distance(a: EccConfig, b: EccConfig) -> float:
    """Weighted distance over the 8 fields. ``bits`` dominates (weight 1000): it alone fixes
    the encoder, so a fair retrieval prefers an exact-width match above everything else,
    then depth, then the option fields."""
    d = abs(a.bits - b.bits) * 1000.0
    d += abs(a.words - b.words) / 100.0
    d += 0.0 if a.mem_type == b.mem_type else 10.0
    d += 0.0 if a.architecture == b.architecture else 10.0
    for flag in ("debug", "diagnostic", "ecc_bypass", "executable"):
        d += 0.0 if getattr(a, flag) == getattr(b, flag) else 2.0
    return d


@dataclass
class RagIndex:
    train: list[EccConfig]

    def retrieve(self, query: EccConfig, k: int = 1) -> list[EccConfig]:
        return sorted(self.train, key=lambda c: config_distance(query, c))[:k]

    def nearest(self, query: EccConfig) -> EccConfig:
        return min(self.train, key=lambda c: config_distance(query, c))
