from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ecc_gen.spec import ParamSpace, addr_width, check_bits, clog2, derived_values, stored_width

# Minimal SECDED check bits (no over-provisioning). ecc-gen is the reference, so minimal Hsiao
# defines correctness; the legacy ceil(log2 bits)+2 over-provisioned one bit at 9, 10, 257.
CHECK_BITS = {8: 5, 9: 5, 10: 5, 32: 7, 64: 8, 128: 9, 257: 10, 512: 11}
EXPECTED_ADDR_WIDTH = {79: 7, 128: 7, 256: 8, 1024: 10, 2048: 11, 4096: 12, 8192: 13}


class TestClog2:
    @pytest.mark.parametrize("n,expected", [(1, 0), (2, 1), (8, 3), (9, 4), (256, 8), (257, 9)])
    def test_values(self, n: int, expected: int) -> None:
        assert clog2(n) == expected

    @given(st.integers(min_value=1, max_value=2**20))
    def test_matches_math(self, n: int) -> None:
        e = clog2(n)
        assert 2**e >= n
        assert e == 0 or 2 ** (e - 1) < n


class TestCheckBits:
    @pytest.mark.parametrize("bits,expected", sorted(CHECK_BITS.items()))
    def test_deployment_widths(self, bits: int, expected: int, space: ParamSpace) -> None:
        assert check_bits(bits, space) == expected

    @given(st.integers(min_value=8, max_value=1024))
    def test_is_minimal_secded(self, bits: int) -> None:
        # r must satisfy the SECDED bound 2**(r-1) >= bits + r, and be MINIMAL: r-1 must fail it.
        space = ParamSpace.load()
        r = check_bits(bits, space)
        assert (1 << (r - 1)) >= bits + r
        assert (1 << (r - 2)) < bits + (r - 1)


class TestDerived:
    def test_stored_width(self, space: ParamSpace) -> None:
        assert stored_width(512, space) == 512 + 11
        assert stored_width(9, space) == 9 + 5  # minimal SECDED, not the legacy 9 + 6

    @pytest.mark.parametrize("words,expected", sorted(EXPECTED_ADDR_WIDTH.items()))
    def test_addr_width_deployment_grid(self, words: int, expected: int, space: ParamSpace) -> None:
        assert addr_width(words, space) == expected

    def test_derived_values_bundle(self, space: ParamSpace) -> None:
        assert derived_values(bits=512, words=8192, space=space) == {
            "check_bits": 11,
            "stored_width": 523,
            "addr_width": 13,
        }
