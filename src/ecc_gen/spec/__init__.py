"""Parameter space, legality rules, config schema + hashing (P1.1, P1.2)."""

from __future__ import annotations

from .config import (
    EccConfig,
    canonical_config,
    config_sha,
    is_legal,
    validate,
)
from .derived import addr_width, check_bits, clog2, derived_values, stored_width
from .param_space import DEFAULT_PARAM_SPACE_PATH, ParamSpace
from .rules import Rule, RuleEngine, Violation, parse_rules

__all__ = [
    "DEFAULT_PARAM_SPACE_PATH",
    "EccConfig",
    "ParamSpace",
    "Rule",
    "RuleEngine",
    "Violation",
    "addr_width",
    "canonical_config",
    "check_bits",
    "clog2",
    "config_sha",
    "derived_values",
    "is_legal",
    "parse_rules",
    "stored_width",
    "validate",
]
