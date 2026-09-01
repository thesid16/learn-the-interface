from __future__ import annotations

from dataclasses import replace

from ecc_gen.spec import ParamSpace, RuleEngine
from ecc_gen.spec.rules import Rule


def _count_legal(space: ParamSpace, rules: list[Rule]) -> int:
    engine = RuleEngine(rules)
    return sum(1 for cfg in space.iter_product_grid() if engine.is_legal(cfg))


class TestEnabledRules:
    def test_only_r1_r2_r3_enabled(self, space: ParamSpace) -> None:
        assert {r.id for r in space.rules} == {"R1", "R2", "R3"}
        # R4, R5 are HYPOTHESIS + enabled:false — parsed but not active.
        assert {r.id for r in space.all_rules} == {"R1", "R2", "R3", "R4", "R5"}

    def test_r2_is_confirmed(self, space: ParamSpace) -> None:
        # Design rule: bw_wait is SP-only (SECDED byte-write is a read-modify-write).
        r2 = next(r for r in space.rules if r.id == "R2")
        assert r2.status == "CONFIRMED"


class TestRuleEvaluation:
    def test_legal_config_passes(self, space: ParamSpace) -> None:
        cfg = {
            "words": 128,
            "bits": 64,
            "mem_type": "DP",
            "debug": False,
            "diagnostic": False,
            "architecture": "basic",
            "ecc_bypass": False,
            "executable": False,
        }
        assert RuleEngine(space.rules).is_legal(cfg)

    def test_bw_wait_on_non_sp_violates_r2(self, space: ParamSpace) -> None:
        cfg = {
            "words": 128,
            "bits": 64,
            "mem_type": "DP",
            "debug": False,
            "diagnostic": False,
            "architecture": "bw_wait",
            "ecc_bypass": False,
            "executable": False,
        }
        violations = RuleEngine(space.rules).evaluate(cfg)
        assert [v.rule_id for v in violations] == ["R2"]


class TestCardinality:
    def test_unconstrained_grid_is_5376(self, space: ParamSpace) -> None:
        assert space.product_grid_size == 5376
        assert space.cardinality["unconstrained"] == 5376

    def test_valid_count_with_bw_wait_requires_sp_is_3584(self, space: ParamSpace) -> None:
        assert _count_legal(space, space.rules) == 3584
        assert space.cardinality["valid_bw_wait_requires_sp"] == 3584

    def test_flipping_r2_to_non_sp_gives_4480(self, space: ParamSpace) -> None:
        # The one-line flip described in param_space.yaml must land on 4,480.
        flipped = [
            replace(r, expr="architecture == 'bw_wait' implies mem_type != 'SP'")
            if r.id == "R2"
            else r
            for r in space.rules
        ]
        assert _count_legal(space, flipped) == 4480
        assert space.cardinality["valid_bw_wait_requires_nonsp"] == 4480
