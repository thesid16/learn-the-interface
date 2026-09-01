"""Config schema, canonicalisation, stable hashing, and validation (P1.1, P1.2).

``EccConfig`` is a thin typed container: the *values* its fields may take come from
``configs/param_space.yaml`` at runtime, not from hard-coded Literals — so the YAML
stays the one source of truth. Domain + legality checks live in :func:`validate`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict

from .param_space import ParamSpace
from .rules import RuleEngine, Violation

__all__ = ["EccConfig", "canonical_config", "config_sha", "is_legal", "validate"]

# Bump if the canonical serialisation ever changes — it invalidates every config_sha.
CANON_SCHEME = 1


class EccConfig(BaseModel):
    """The eight fields the generator takes. Frozen and hashable."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    words: int
    bits: int
    mem_type: str
    debug: bool
    diagnostic: bool
    architecture: str
    ecc_bypass: bool
    executable: bool

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump()


def canonical_config(cfg: EccConfig) -> dict[str, Any]:
    """Deterministic, key-sorted view used for hashing and byte-stable serialisation."""
    d = cfg.model_dump()
    return {k: d[k] for k in sorted(d)}


def config_sha(cfg: EccConfig) -> str:
    """Stable SHA-256 over the canonical config. Same config → same digest, always."""
    payload = {"scheme": CANON_SCHEME, "config": canonical_config(cfg)}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def validate(cfg: EccConfig, space: ParamSpace) -> list[Violation]:
    """Domain checks (from the YAML) followed by the enabled legality rules.

    Empty list ⇒ the generator accepts this config. Domain violations are namespaced
    ``DOMAIN:<field>``; legality violations carry their rule id (``R2`` …).
    """
    violations: list[Violation] = []

    for name in space.int_params:
        lo, hi = space.train_bounds(name)
        val = int(getattr(cfg, name))
        if not lo <= val <= hi:
            violations.append(
                Violation(f"DOMAIN:{name}", f"{name}={val} outside [{lo}, {hi}]", "CONFIRMED")
            )

    for name in space.enum_params:
        allowed = space.enum_values(name)
        val = getattr(cfg, name)
        if val not in allowed:
            violations.append(
                Violation(f"DOMAIN:{name}", f"{name}={val!r} not in {allowed}", "CONFIRMED")
            )

    violations.extend(RuleEngine(space.rules).evaluate(_rule_context(cfg)))
    return violations


def is_legal(cfg: EccConfig, space: ParamSpace) -> bool:
    return not validate(cfg, space)


def _rule_context(cfg: EccConfig) -> Mapping[str, Any]:
    """The variable bindings a rule expression may reference (the eight fields)."""
    return cfg.model_dump()
