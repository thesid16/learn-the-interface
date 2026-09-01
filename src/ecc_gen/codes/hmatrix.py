"""SECDED H-matrix construction, encode/decode, and structural verification (P1.3).

Pure combinatorics over integers — no config/YAML/RTL knowledge lives here. A column
is an ``r``-bit integer mask (bit *i* set ⇒ that codeword position participates in
check bit *i*). The codeword is systematic: positions ``[0, k)`` are data, positions
``[k, k+r)`` are the check bits, whose columns are the ``r`` unit vectors.

**Why odd-weight columns give SECDED (Hsiao).** Every column is distinct, nonzero, and
has *odd* Hamming weight. A single-bit error yields a syndrome equal to that bit's
column — odd weight, and unique (columns are distinct) ⇒ *corrected*. A double-bit
error yields the XOR of two odd-weight columns — *even* weight, and nonzero (columns
distinct) ⇒ *detected but not correctable*. The no-error syndrome is 0 (even). Because
single-error syndromes are exactly the odd-weight columns and double-error syndromes
are even, the two can never alias: SEC and DED are cleanly separated by parity. This
structural fact is what the property tests assert across all widths.

The construction is pluggable via :func:`build_hmatrix` (``construction=``) so the
default (Hsiao) can be swapped for an alternative construction, without touching the codec.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from enum import Enum

__all__ = [
    "CONSTRUCTIONS",
    "DecodeResult",
    "DecodeStatus",
    "HMatrix",
    "build_hmatrix",
    "hsiao_capacity",
    "hsiao_columns",
    "verify_secded_structure",
]


class DecodeStatus(Enum):
    NO_ERROR = "no_error"
    CORRECTED = "corrected"  # single-bit error, corrected
    DOUBLE_DETECTED = "double_detected"  # >=2-bit error, flagged uncorrectable


@dataclass(frozen=True)
class DecodeResult:
    status: DecodeStatus
    data: int  # recovered data bits (meaningful for NO_ERROR / CORRECTED)
    error_position: int | None  # codeword index of the corrected bit, if any


def _odd_weight_masks(r: int, min_weight: int) -> Iterator[int]:
    """Odd-weight masks over ``r`` rows, weight-ascending then lexicographic. Deterministic."""
    for weight in range(min_weight, r + 1, 2):
        for combo in itertools.combinations(range(r), weight):
            mask = 0
            for i in combo:
                mask |= 1 << i
            yield mask


def hsiao_capacity(r: int) -> int:
    """How many data columns ``r`` check bits admit: odd-weight vectors of weight >= 3."""
    return (1 << (r - 1)) - r


def hsiao_columns(k: int, r: int) -> tuple[int, ...]:
    """The ``n = k + r`` columns of a systematic Hsiao SECDED code.

    Data columns are the first ``k`` odd-weight (>= 3) masks; check columns are the ``r``
    unit vectors. Raises if ``r`` check bits cannot host ``k`` data bits.
    """
    if r < 3:
        raise ValueError(f"SECDED needs r >= 3 check bits, got r={r}")
    capacity = hsiao_capacity(r)
    if k > capacity:
        raise ValueError(
            f"Hsiao SECDED: r={r} check bits host at most {capacity} data bits, got k={k}"
        )
    data_cols = list(itertools.islice(_odd_weight_masks(r, min_weight=3), k))
    check_cols = [1 << i for i in range(r)]
    return tuple(data_cols + check_cols)


# construction registry — pluggable per the H-matrix design decision
CONSTRUCTIONS: dict[str, Callable[[int, int], tuple[int, ...]]] = {
    "hsiao": hsiao_columns,
}


@dataclass(frozen=True)
class HMatrix:
    """A systematic SECDED parity-check matrix plus its codec.

    ``columns[0:k]`` are data-bit columns, ``columns[k:k+r]`` are check-bit columns.
    """

    k: int  # data bits
    r: int  # check bits
    columns: tuple[int, ...]  # length n = k + r, each an r-bit mask
    construction: str = "hsiao"

    _index: dict[int, int] = field(default_factory=dict, init=False, compare=False, repr=False)
    _data_row_masks: tuple[int, ...] = field(
        default_factory=tuple, init=False, compare=False, repr=False
    )
    _full_row_masks: tuple[int, ...] = field(
        default_factory=tuple, init=False, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        if len(self.columns) != self.k + self.r:
            raise ValueError(f"expected {self.k + self.r} columns, got {len(self.columns)}")
        object.__setattr__(self, "_index", {col: p for p, col in enumerate(self.columns)})
        data_masks = []
        full_masks = []
        for i in range(self.r):
            data_mask = 0
            full_mask = 0
            for p, col in enumerate(self.columns):
                if (col >> i) & 1:
                    full_mask |= 1 << p
                    if p < self.k:
                        data_mask |= 1 << p
            data_masks.append(data_mask)
            full_masks.append(full_mask)
        object.__setattr__(self, "_data_row_masks", tuple(data_masks))
        object.__setattr__(self, "_full_row_masks", tuple(full_masks))

    @property
    def n(self) -> int:
        return self.k + self.r

    @property
    def data_columns(self) -> tuple[int, ...]:
        return self.columns[: self.k]

    @property
    def check_columns(self) -> tuple[int, ...]:
        return self.columns[self.k :]

    def check_equations(self) -> list[tuple[int, ...]]:
        """For each check bit, the data-bit indices it XORs (drives RTL emission in P1.4)."""
        eqs: list[tuple[int, ...]] = []
        for i in range(self.r):
            eqs.append(tuple(j for j in range(self.k) if (self.columns[j] >> i) & 1))
        return eqs

    def encode(self, data: int) -> int:
        """Systematic codeword for ``data`` (0 <= data < 2**k): data in low k bits, check above."""
        if not 0 <= data < (1 << self.k):
            raise ValueError(f"data out of range for k={self.k}: {data}")
        check = 0
        for i in range(self.r):
            if (data & self._data_row_masks[i]).bit_count() & 1:
                check |= 1 << i
        return data | (check << self.k)

    def syndrome(self, codeword: int) -> int:
        s = 0
        for i in range(self.r):
            if (codeword & self._full_row_masks[i]).bit_count() & 1:
                s |= 1 << i
        return s

    def decode(self, codeword: int) -> DecodeResult:
        """Decode a (possibly corrupted) codeword. Corrects 1-bit, detects 2-bit errors."""
        data_mask = (1 << self.k) - 1
        s = self.syndrome(codeword)
        if s == 0:
            return DecodeResult(DecodeStatus.NO_ERROR, codeword & data_mask, None)
        if s.bit_count() & 1:  # odd-weight syndrome ⇒ single error at column == s
            pos = self._index.get(s)
            if pos is None:  # odd but not a column ⇒ >2 errors; refuse to miscorrect
                return DecodeResult(DecodeStatus.DOUBLE_DETECTED, codeword & data_mask, None)
            corrected = codeword ^ (1 << pos)
            return DecodeResult(DecodeStatus.CORRECTED, corrected & data_mask, pos)
        return DecodeResult(DecodeStatus.DOUBLE_DETECTED, codeword & data_mask, None)


def build_hmatrix(k: int, r: int, construction: str = "hsiao") -> HMatrix:
    """Build an :class:`HMatrix` using a registered construction (default Hsiao)."""
    try:
        builder = CONSTRUCTIONS[construction]
    except KeyError:
        raise ValueError(
            f"unknown H-matrix construction {construction!r}; "
            f"available: {sorted(CONSTRUCTIONS)}"
        ) from None
    return HMatrix(k=k, r=r, columns=builder(k, r), construction=construction)


def verify_secded_structure(h: HMatrix) -> list[str]:
    """Return structural problems (empty ⇒ a valid odd-weight-column SECDED matrix).

    Distinct + nonzero + odd-weight columns is equivalent to SECDED correctness (see the
    module docstring), so this is the fast per-width check the property tests rely on.
    """
    problems: list[str] = []
    cols = h.columns
    if len(cols) != h.n:
        problems.append(f"column count {len(cols)} != n={h.n}")
    if any(c == 0 for c in cols):
        problems.append("zero column present (that bit's error is undetectable)")
    if len(set(cols)) != len(cols):
        problems.append("duplicate columns present (syndrome aliasing)")
    if any(c.bit_count() % 2 == 0 for c in cols):
        problems.append("even-weight column present (breaks SEC/DED separation)")
    if any(c >> h.r for c in cols):
        problems.append("column has a bit above row r")
    expected_check = tuple(1 << i for i in range(h.r))
    if h.check_columns != expected_check:
        problems.append("check columns are not the r unit vectors (not systematic)")
    return problems
