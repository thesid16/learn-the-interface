"""Template context builders — structured data only, never Verilog text.

All Verilog syntax lives in the ``.j2`` templates (CONVENTIONS.md invariant 6); these helpers
only turn an :class:`HMatrix` into ordered lists of integers/bit-strings for the templates
to expand. Ordering is deterministic (by index), for byte-reproducible output.
"""

from __future__ import annotations

from typing import TypedDict

from ..codes.hmatrix import HMatrix


class Equation(TypedDict):
    index: int
    terms: list[int]


class DataColumn(TypedDict):
    index: int
    bits: str


def equations(h: HMatrix) -> list[Equation]:
    """For each check bit, the data-bit indices it XORs (empty ⇒ template emits 1'b0)."""
    return [
        {"index": i, "terms": list(terms)} for i, terms in enumerate(h.check_equations())
    ]


def data_columns(h: HMatrix) -> list[DataColumn]:
    """For each data bit, its H-matrix column as an r-wide binary string (MSB..LSB)."""
    return [{"index": j, "bits": format(h.columns[j], f"0{h.r}b")} for j in range(h.k)]
