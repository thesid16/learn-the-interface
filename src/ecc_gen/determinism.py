"""Determinism harness (P1.7).

Generating the same config twice must produce byte-identical files (CONVENTIONS.md invariant 2)
— the golden-diff gate and every dataset label depend on it. This checks it empirically
over the product grid (or any config iterable).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from .generate import generate_files
from .spec.config import EccConfig, config_sha, is_legal
from .spec.param_space import ParamSpace


def iter_product_configs(space: ParamSpace) -> Iterator[EccConfig]:
    """The legal product-grid configs (3,584) as :class:`EccConfig` objects."""
    for values in space.iter_product_grid():
        cfg = EccConfig(**values)
        if is_legal(cfg, space):
            yield cfg


def is_deterministic(cfg: EccConfig, space: ParamSpace) -> bool:
    return generate_files(cfg, space) == generate_files(cfg, space)


@dataclass
class DetReport:
    checked: int = 0
    nondeterministic: list[str] = field(default_factory=list)  # config_shas

    @property
    def ok(self) -> bool:
        return self.checked > 0 and not self.nondeterministic


def run(space: ParamSpace, configs: Iterable[EccConfig]) -> DetReport:
    report = DetReport()
    for cfg in configs:
        report.checked += 1
        if not is_deterministic(cfg, space):
            report.nondeterministic.append(config_sha(cfg))
    return report
