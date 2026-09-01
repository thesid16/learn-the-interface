"""SECDED coding: H-matrix construction, encode/decode, verification (P1.3).

``hmatrix.py`` is pure combinatorics; the bridge from a data width to an
:class:`HMatrix` (which needs the check-bit count) lives here so the pure module
stays free of any dependency on the parameter space.
"""

from __future__ import annotations

from ..spec.derived import check_bits
from ..spec.param_space import ParamSpace
from .hmatrix import (
    CONSTRUCTIONS,
    DecodeResult,
    DecodeStatus,
    HMatrix,
    build_hmatrix,
    hsiao_capacity,
    hsiao_columns,
    verify_secded_structure,
)

__all__ = [
    "CONSTRUCTIONS",
    "DecodeResult",
    "DecodeStatus",
    "HMatrix",
    "build_hmatrix",
    "hmatrix_for_bits",
    "hsiao_capacity",
    "hsiao_columns",
    "verify_secded_structure",
]


def hmatrix_for_bits(bits: int, space: ParamSpace, construction: str = "hsiao") -> HMatrix:
    """Build the SECDED H-matrix for a data width, using the YAML check-bit formula."""
    return build_hmatrix(k=bits, r=check_bits(bits, space), construction=construction)
