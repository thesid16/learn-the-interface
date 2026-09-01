"""Torch-free data prep for the seq2seq DSL model."""

from __future__ import annotations

from collections.abc import Sequence

from ecc_data.nl import synth_nl
from ecc_gen.spec import EccConfig, ParamSpace

from .serialize import serialize, serialize_text


def build_pairs(
    configs: Sequence[EccConfig], space: ParamSpace, nl_per: int = 4
) -> list[tuple[str, list[str]]]:
    """(NL spec, 8 value tokens) pairs — the seq2seq training/eval data."""
    pairs: list[tuple[str, list[str]]] = []
    for cfg in configs:
        values = serialize(cfg, space)
        for variant in range(nl_per):
            pairs.append((synth_nl(cfg, variant), values))
    return pairs


def corpus_texts(configs: Sequence[EccConfig], space: ParamSpace, nl_per: int = 4) -> list[str]:
    """Text for training the config-aware BPE: NL specs + serialized configs."""
    texts: list[str] = []
    for cfg in configs:
        for variant in range(nl_per):
            texts.append(synth_nl(cfg, variant))
        texts.append(serialize_text(cfg, space))
    return texts
