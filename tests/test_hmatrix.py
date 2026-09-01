from __future__ import annotations

import itertools
import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ecc_gen.codes import (
    DecodeStatus,
    HMatrix,
    build_hmatrix,
    hmatrix_for_bits,
    hsiao_capacity,
    hsiao_columns,
    verify_secded_structure,
)
from ecc_gen.spec import ParamSpace

PRODUCT_BITS = [8, 9, 10, 32, 64, 128, 257, 512]


def _pairs(n: int, rng: random.Random, exhaustive_max: int, sample: int) -> list[tuple[int, int]]:
    if n <= exhaustive_max:
        return list(itertools.combinations(range(n), 2))
    seen: set[tuple[int, int]] = set()
    out: list[tuple[int, int]] = []
    while len(out) < sample:
        a, b = rng.randrange(n), rng.randrange(n)
        if a == b:
            continue
        key = (min(a, b), max(a, b))
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _check_no_error(h: HMatrix, data: int) -> None:
    res = h.decode(h.encode(data))
    assert res.status is DecodeStatus.NO_ERROR
    assert res.data == data


def _check_single(h: HMatrix, data: int, positions: list[int]) -> None:
    cw = h.encode(data)
    for p in positions:
        res = h.decode(cw ^ (1 << p))
        assert res.status is DecodeStatus.CORRECTED, (h.k, p)
        assert res.error_position == p
        assert res.data == data  # corrected back to the original data


def _check_double(h: HMatrix, data: int, pairs: list[tuple[int, int]]) -> None:
    cw = h.encode(data)
    for a, b in pairs:
        res = h.decode(cw ^ (1 << a) ^ (1 << b))
        assert res.status is DecodeStatus.DOUBLE_DETECTED, (h.k, a, b)


class TestStructure:
    def test_every_width_8_to_1024_is_valid_secded(self, space: ParamSpace) -> None:
        # The load-bearing invariant: no zero/duplicate columns, all odd-weight, systematic.
        for bits in range(8, 1025):
            h = hmatrix_for_bits(bits, space)
            assert h.k == bits
            assert h.n == bits + h.r
            problems = verify_secded_structure(h)
            assert problems == [], (bits, problems)

    def test_check_columns_are_unit_vectors(self, space: ParamSpace) -> None:
        h = hmatrix_for_bits(64, space)
        assert h.check_columns == tuple(1 << i for i in range(h.r))

    def test_columns_all_odd_weight(self, space: ParamSpace) -> None:
        h = hmatrix_for_bits(128, space)
        assert all(c.bit_count() % 2 == 1 for c in h.columns)


class TestCodec:
    @pytest.mark.parametrize("bits", PRODUCT_BITS)
    def test_sec_and_ded_at_product_widths(self, bits: int, space: ParamSpace) -> None:
        h = hmatrix_for_bits(bits, space)
        rng = random.Random(1234 + bits)
        payloads = [0, (1 << bits) - 1, *[rng.getrandbits(bits) for _ in range(3)]]
        all_positions = list(range(h.n))
        for data in payloads:
            _check_no_error(h, data)
            _check_single(h, data, all_positions)  # exhaustive single-bit correction
        # exhaustive double-bit detection where cheap, sampled where wide
        pairs = _pairs(h.n, rng, exhaustive_max=300, sample=4000)
        _check_double(h, payloads[2], pairs)

    @given(payload=st.data())
    @settings(max_examples=60, deadline=None)
    def test_random_widths(self, space: ParamSpace, payload: st.DataObject) -> None:
        bits = payload.draw(st.integers(min_value=8, max_value=512))
        data = payload.draw(st.integers(min_value=0, max_value=(1 << bits) - 1))
        h = hmatrix_for_bits(bits, space)
        rng = random.Random((data << 10) ^ bits)
        _check_no_error(h, data)
        _check_single(h, data, rng.sample(range(h.n), min(h.n, 40)))
        _check_double(h, data, _pairs(h.n, rng, exhaustive_max=0, sample=40))


class TestConstruction:
    def test_unknown_construction_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown H-matrix construction"):
            build_hmatrix(8, 5, construction="nope")

    def test_capacity(self) -> None:
        assert hsiao_capacity(5) == 11  # 2**4 - 5
        with pytest.raises(ValueError, match="host at most"):
            hsiao_columns(12, 5)

    def test_r_too_small_raises(self) -> None:
        with pytest.raises(ValueError, match="r >= 3"):
            hsiao_columns(2, 2)
