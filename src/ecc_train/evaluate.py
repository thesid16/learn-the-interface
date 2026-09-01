"""Scoring for the nn-copy memorization probe (renamed from the old "RAG" row).

nn-copy retrieves the single nearest train config (by parameter distance) and RETURNS it as the
answer — no model, no generation. So the headline metric is config-exact-match: a different config
emits different RTL. We also report encoder-match (nearest.bits == query.bits ⇒ the width-only
encoder is byte-identical) and per-field accuracy, which together expose *why* nn-copy fails on
held-out widths. The real RAG row (``ecc-rag``) instead few-shots the k nearest into a base model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ecc_gen.spec import EccConfig

from .rag import FIELDS, RagIndex


@dataclass
class NnCopyMetrics:
    split: str
    n: int
    config_exact: float  # nearest == query on all 8 fields (== design byte-correct)
    encoder_match: float  # nearest.bits == query.bits (encoder<n>.v byte-identical)
    field_accuracy: float  # mean fraction of the 8 fields the nearest gets right


def evaluate_nn_copy(index: RagIndex, test: Sequence[EccConfig], split: str) -> NnCopyMetrics:
    if not test:
        return NnCopyMetrics(split, 0, 0.0, 0.0, 0.0)
    exact = enc = field_hits = 0
    for query in test:
        r = index.nearest(query)
        if all(getattr(r, f) == getattr(query, f) for f in FIELDS):
            exact += 1
        if r.bits == query.bits:
            enc += 1
        field_hits += sum(1 for f in FIELDS if getattr(r, f) == getattr(query, f))
    n = len(test)
    return NnCopyMetrics(
        split=split,
        n=n,
        config_exact=exact / n,
        encoder_match=enc / n,
        field_accuracy=field_hits / (n * len(FIELDS)),
    )
