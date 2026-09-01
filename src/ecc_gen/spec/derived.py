"""Derived quantities: ``check_bits``, ``stored_width``, ``addr_width`` (P1.2 support).

``stored_width`` and ``addr_width`` come from formula strings in the YAML, evaluated with
the safe numeric evaluator. ``check_bits`` is **minimal SECDED**: the smallest number of
check bits admitting a single-error-correcting, double-error-detecting Hsiao code for the
given data width — no over-provisioning. ``ecc-gen`` is the reference, so there is no
external formula to match; minimal Hsiao defines correctness. See ``docs/SPEC.md``.
"""

from __future__ import annotations

from .expr import evaluate_number
from .param_space import ParamSpace

__all__ = ["addr_width", "check_bits", "clog2", "derived_values", "stored_width"]


def clog2(n: int) -> int:
    """Exact integer ceil(log2(n)) for n >= 1 (== 0 for n <= 1)."""
    if n <= 1:
        return 0
    return (n - 1).bit_length()


def check_bits(bits: int, space: ParamSpace) -> int:
    """Minimal SECDED check bits: the smallest ``r`` with ``2**(r-1) >= bits + r`` — the
    single-error-correct + double-error-detect bound. This equals the minimal Hsiao r (its
    odd-weight-column capacity ``2**(r-1) - r`` covers ``bits``) at every width. No
    over-provisioning; it shrinks the legacy ``ceil(log2 bits)+2`` by a bit at 9, 10, 257."""
    r = 2
    while (1 << (r - 1)) < bits + r:
        r += 1
    return r


def addr_width(words: int, space: ParamSpace) -> int:
    return int(evaluate_number(space.addr_width_formula, {"words": words}))


def stored_width(bits: int, space: ParamSpace) -> int:
    cb = check_bits(bits, space)
    return int(evaluate_number(space.stored_width_formula, {"bits": bits, "check_bits": cb}))


def derived_values(bits: int, words: int, space: ParamSpace) -> dict[str, int]:
    """All derived quantities for a config, as shown in the UI's derived-values row."""
    cb = check_bits(bits, space)
    return {
        "check_bits": cb,
        "stored_width": bits + cb,
        "addr_width": addr_width(words, space),
    }
