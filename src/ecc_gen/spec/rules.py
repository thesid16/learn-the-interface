"""The legality-rule engine (P1.1).

Rules live in ``configs/param_space.yaml`` and are *never* reimplemented in Python
(or TypeScript). This module only parses and evaluates them, so changing the
``bw_wait`` RMW rule or the check-bit formula stays a one-line YAML edit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .expr import evaluate_bool

__all__ = ["Rule", "RuleEngine", "Violation", "parse_rules"]


@dataclass(frozen=True)
class Rule:
    """One legality constraint. The config is legal (w.r.t. this rule) when ``expr`` is True."""

    id: str
    expr: str
    status: str  # CONFIRMED | DISPUTED | HYPOTHESIS | UNVERIFIED
    message: str
    enabled: bool = True
    source: str | None = None
    note: str | None = None


@dataclass(frozen=True)
class Violation:
    """A rule (or domain constraint) that a config failed."""

    rule_id: str
    message: str
    status: str


def parse_rules(raw: Sequence[Mapping[str, Any]]) -> list[Rule]:
    """Parse the ``rules:`` list from the YAML into :class:`Rule` objects (all of them)."""
    rules: list[Rule] = []
    for item in raw:
        rules.append(
            Rule(
                id=str(item["id"]),
                expr=str(item["expr"]),
                status=str(item.get("status", "UNVERIFIED")),
                message=str(item.get("message", item["id"])),
                enabled=bool(item.get("enabled", True)),
                source=(str(item["source"]) if item.get("source") is not None else None),
                note=(str(item["note"]) if item.get("note") is not None else None),
            )
        )
    return rules


class RuleEngine:
    """Evaluates the *enabled* subset of the legality rules against a config dict."""

    def __init__(self, rules: Sequence[Rule]):
        self.rules: tuple[Rule, ...] = tuple(r for r in rules if r.enabled)

    def evaluate(self, config: Mapping[str, Any]) -> list[Violation]:
        """Return every enabled rule the config violates (empty list ⇒ legal)."""
        violations: list[Violation] = []
        for rule in self.rules:
            if not evaluate_bool(rule.expr, config):
                violations.append(Violation(rule.id, rule.message, rule.status))
        return violations

    def is_legal(self, config: Mapping[str, Any]) -> bool:
        return not self.evaluate(config)
