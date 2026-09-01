from __future__ import annotations

import pytest

from ecc_gen.spec.expr import ExprError, evaluate_bool, evaluate_number


class TestBool:
    def test_comparison(self) -> None:
        assert evaluate_bool("bits >= 8", {"bits": 8}) is True
        assert evaluate_bool("bits >= 8", {"bits": 7}) is False

    def test_membership(self) -> None:
        assert evaluate_bool("mem_type in ['SP', 'DP', 'DPREG']", {"mem_type": "DP"}) is True
        assert evaluate_bool("mem_type in ['SP', 'DP', 'DPREG']", {"mem_type": "XX"}) is False

    def test_and_or_not(self) -> None:
        ctx = {"ecc_bypass": True, "architecture": "bw_wait"}
        assert evaluate_bool("not (ecc_bypass and architecture == 'bw_wait')", ctx) is False
        ctx2 = {"ecc_bypass": False, "architecture": "bw_wait"}
        assert evaluate_bool("not (ecc_bypass and architecture == 'bw_wait')", ctx2) is True

    @pytest.mark.parametrize("a", [False, True])
    @pytest.mark.parametrize("b", [False, True])
    def test_implies_truth_table(self, a: bool, b: bool) -> None:
        assert evaluate_bool("a implies b", {"a": a, "b": b}) == ((not a) or b)

    @pytest.mark.parametrize("a", [False, True])
    @pytest.mark.parametrize("b", [False, True])
    @pytest.mark.parametrize("c", [False, True])
    def test_implies_right_associative(self, a: bool, b: bool, c: bool) -> None:
        # a implies b implies c  ==  a implies (b implies c)
        expected = (not a) or ((not b) or c)
        assert evaluate_bool("a implies b implies c", {"a": a, "b": b, "c": c}) == expected

    def test_implies_matches_the_r2_rule(self) -> None:
        expr = "architecture == 'bw_wait' implies mem_type == 'SP'"
        assert evaluate_bool(expr, {"architecture": "bw_wait", "mem_type": "SP"}) is True
        assert evaluate_bool(expr, {"architecture": "bw_wait", "mem_type": "DP"}) is False
        assert evaluate_bool(expr, {"architecture": "basic", "mem_type": "DP"}) is True

    def test_unknown_identifier_raises(self) -> None:
        with pytest.raises(ExprError):
            evaluate_bool("nope >= 1", {"bits": 8})

    def test_disallowed_call_raises(self) -> None:
        with pytest.raises(ExprError):
            evaluate_bool("__import__('os')", {})


class TestNumber:
    def test_check_bit_formula(self) -> None:
        assert int(evaluate_number("ceil(log2(bits)) + 2", {"bits": 8})) == 5
        assert int(evaluate_number("ceil(log2(bits)) + 2", {"bits": 257})) == 11

    def test_references_context(self) -> None:
        assert evaluate_number("bits + check_bits", {"bits": 512, "check_bits": 11}) == 523

    def test_rejects_comparison(self) -> None:
        with pytest.raises(ExprError):
            evaluate_number("bits > 3", {"bits": 8})

    def test_rejects_unknown_function(self) -> None:
        with pytest.raises(ExprError):
            evaluate_number("frobnicate(bits)", {"bits": 8})
