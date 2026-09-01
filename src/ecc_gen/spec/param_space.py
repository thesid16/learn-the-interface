"""Loader for ``configs/param_space.yaml`` — the single source of truth (P1.1).

Everything about the parameter domain, the derived-quantity formulas, the legality
rules, and the expected cardinalities is read from the YAML. Nothing here hard-codes
a range, an enum value, or a rule.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Mapping
from functools import cached_property
from pathlib import Path
from typing import Any, cast

import yaml

from .rules import Rule, parse_rules

__all__ = ["DEFAULT_PARAM_SPACE_PATH", "ParamSpace"]

# repo_root/src/ecc_gen/spec/param_space.py -> parents[3] == repo_root
DEFAULT_PARAM_SPACE_PATH = Path(__file__).resolve().parents[3] / "configs" / "param_space.yaml"


class ParamSpace:
    """Parsed view over the parameter-space YAML."""

    def __init__(self, data: Mapping[str, Any]):
        self._data = data

    # -- loading ----------------------------------------------------------- #
    @classmethod
    def load(cls, path: Path | str = DEFAULT_PARAM_SPACE_PATH) -> ParamSpace:
        with Path(path).open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a top-level mapping")
        return cls(data)

    # -- parameters -------------------------------------------------------- #
    @property
    def parameters(self) -> Mapping[str, Any]:
        return cast(Mapping[str, Any], self._data["parameters"])

    @cached_property
    def field_order(self) -> tuple[str, ...]:
        """Parameter names in declaration order (the canonical field order)."""
        return tuple(self.parameters.keys())

    def param_type(self, name: str) -> str:
        return str(self.parameters[name]["type"])

    @cached_property
    def int_params(self) -> tuple[str, ...]:
        return tuple(n for n in self.field_order if self.param_type(n) == "int")

    @cached_property
    def enum_params(self) -> tuple[str, ...]:
        return tuple(n for n in self.field_order if self.param_type(n) == "enum")

    @cached_property
    def bool_params(self) -> tuple[str, ...]:
        return tuple(n for n in self.field_order if self.param_type(n) == "bool")

    def enum_values(self, name: str) -> list[Any]:
        return list(self.parameters[name]["values"])

    def product_grid(self, name: str) -> list[int]:
        return list(self.parameters[name]["product_grid"])

    def train_bounds(self, name: str) -> tuple[int, int]:
        rng = self.parameters[name]["train_range"]
        return int(rng["min"]), int(rng["max"])

    def domain(self, name: str) -> list[Any]:
        """The product-grid domain for one parameter (ints/enums/bools)."""
        t = self.param_type(name)
        if t == "int":
            return list(self.product_grid(name))
        if t == "enum":
            return self.enum_values(name)
        if t == "bool":
            return [False, True]
        raise ValueError(f"unknown parameter type {t!r} for {name!r}")

    def iter_product_grid(self) -> Iterator[dict[str, Any]]:
        """Yield every config in the *product* grid (the deployment grid → ``test_id``)."""
        names = self.field_order
        domains = [self.domain(n) for n in names]
        for combo in itertools.product(*domains):
            yield dict(zip(names, combo, strict=True))

    @cached_property
    def product_grid_size(self) -> int:
        size = 1
        for n in self.field_order:
            size *= len(self.domain(n))
        return size

    # -- ecc / derived formulas ------------------------------------------- #
    @property
    def _ecc(self) -> Mapping[str, Any]:
        return cast(Mapping[str, Any], self._data["ecc"])

    @property
    def check_bits_formula(self) -> str:
        return str(self._ecc["check_bits_formula"])

    @property
    def addr_width_formula(self) -> str:
        return str(self._ecc["derived"]["addr_width"])

    @property
    def stored_width_formula(self) -> str:
        return str(self._ecc["derived"]["stored_width"])

    # -- rules ------------------------------------------------------------- #
    @cached_property
    def all_rules(self) -> list[Rule]:
        return parse_rules(self._data.get("rules", []))

    @cached_property
    def rules(self) -> list[Rule]:
        """Enabled rules only."""
        return [r for r in self.all_rules if r.enabled]

    # -- bookkeeping ------------------------------------------------------- #
    @property
    def cardinality(self) -> Mapping[str, int]:
        return cast(Mapping[str, int], self._data.get("cardinality", {}))
