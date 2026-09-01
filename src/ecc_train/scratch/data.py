"""Torch-free data prep for the DSL model: (NL spec -> config JSON) pairs + parsing."""

from __future__ import annotations

import json
from collections.abc import Sequence

from ecc_data.nl import synth_nl
from ecc_gen.spec import EccConfig, ParamSpace, canonical_config, is_legal


def target_text(cfg: EccConfig) -> str:
    """The canonical config the model must emit (compact, key-sorted JSON)."""
    return json.dumps(canonical_config(cfg), sort_keys=True, separators=(",", ":"))


def build_pairs(configs: Sequence[EccConfig], nl_per: int = 2) -> list[tuple[str, str]]:
    """(prompt, target) pairs: an NL spec in, the config JSON out. Deterministic."""
    pairs: list[tuple[str, str]] = []
    for cfg in configs:
        tgt = target_text(cfg)
        for variant in range(nl_per):
            pairs.append((synth_nl(cfg, variant), tgt))
    return pairs


def parse_config(text: str, space: ParamSpace) -> EccConfig | None:
    """Parse a model-generated config JSON back into an EccConfig, or None if malformed."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    try:
        return EccConfig(**data)
    except Exception:
        return None


def is_legal_config(cfg: EccConfig, space: ParamSpace) -> bool:
    return is_legal(cfg, space)
