"""Leakage audit (P2.8 / RQ4).

Two measurements, both published: (1) config-hash intersection between train and every test
split — must be empty; (2) the MinHash near-duplicate rate on the *output text* (L_raw)
between train and each test split — because a templated corpus can have near-identical
outputs across nominally-disjoint splits, and that inflates every reported number. A
lightweight, dependency-free MinHash is used (sampled for the large train side).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_WORD = re.compile(r"\w+|[^\s\w]")


def _shingles(text: str, k: int = 5) -> set[str]:
    toks = _WORD.findall(text)
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def minhash(text: str, num_hashes: int = 64, k: int = 5) -> tuple[int, ...]:
    shingles = _shingles(text, k)
    if not shingles:
        return (0,) * num_hashes
    sig = []
    for h in range(num_hashes):
        sig.append(min(hash((h, s)) & 0xFFFFFFFF for s in shingles))
    return tuple(sig)


def jaccard_estimate(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    return sum(1 for x, y in zip(a, b, strict=True) if x == y) / len(a)


@dataclass
class LeakageResult:
    split: str
    config_hash_overlap: int  # exact config_sha intersection with train (must be 0)
    near_dup_rate: float  # fraction of test items with an L_raw near-dup in train
    threshold: float


def config_hash_overlap(train_shas: set[str], test_shas: set[str]) -> int:
    return len(train_shas & test_shas)


def near_dup_rate(
    train_texts: Sequence[str], test_texts: Sequence[str], threshold: float = 0.8
) -> float:
    """Fraction of test texts whose best MinHash Jaccard vs any train text exceeds threshold."""
    if not test_texts or not train_texts:
        return 0.0
    train_sigs = [minhash(t) for t in train_texts]
    hits = 0
    for text in test_texts:
        sig = minhash(text)
        best = max(jaccard_estimate(sig, ts) for ts in train_sigs)
        if best >= threshold:
            hits += 1
    return hits / len(test_texts)


def audit(
    train_shas: set[str],
    train_texts: Sequence[str],
    test_split_shas: Mapping[str, set[str]],
    test_split_texts: Mapping[str, Sequence[str]],
    threshold: float = 0.8,
) -> list[LeakageResult]:
    results: list[LeakageResult] = []
    for split in sorted(test_split_shas):
        results.append(
            LeakageResult(
                split=split,
                config_hash_overlap=config_hash_overlap(train_shas, test_split_shas[split]),
                near_dup_rate=near_dup_rate(
                    train_texts, test_split_texts.get(split, []), threshold
                ),
                threshold=threshold,
            )
        )
    return results
