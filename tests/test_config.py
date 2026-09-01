from __future__ import annotations

import pytest

from ecc_gen.spec import EccConfig, ParamSpace, canonical_config, config_sha, is_legal, validate


def _cfg(**over: object) -> EccConfig:
    base: dict[str, object] = {
        "words": 128,
        "bits": 64,
        "mem_type": "DP",
        "debug": False,
        "diagnostic": False,
        "architecture": "basic",
        "ecc_bypass": False,
        "executable": False,
    }
    base.update(over)
    return EccConfig(**base)


class TestHashing:
    def test_sha_is_hex64(self) -> None:
        digest = config_sha(_cfg())
        assert len(digest) == 64
        assert all(c in "0123456789abcdef" for c in digest)

    def test_same_config_same_hash(self) -> None:
        assert config_sha(_cfg()) == config_sha(_cfg())

    def test_pinned_digest_is_stable(self) -> None:
        # Regression guard: a change here means the canonical serialisation changed and
        # every config_sha (and any splits.lock keyed on it) is invalidated. Bump
        # CANON_SCHEME deliberately if you mean to.
        assert config_sha(_cfg()) == (
            "67f73fc3cb1126169a18fcbfdfedd8836098b958a5faf18df964b8396111ee2d"
        )

    def test_field_order_does_not_matter(self) -> None:
        a = EccConfig(
            words=128, bits=64, mem_type="DP", debug=False,
            diagnostic=False, architecture="basic", ecc_bypass=False, executable=False,
        )
        b = EccConfig(
            executable=False, ecc_bypass=False, architecture="basic", diagnostic=False,
            debug=False, mem_type="DP", bits=64, words=128,
        )
        assert config_sha(a) == config_sha(b)

    @pytest.mark.parametrize(
        "field,value",
        [
            ("words", 256), ("bits", 32), ("mem_type", "SP"), ("debug", True),
            ("diagnostic", True), ("architecture", "bw_wait"), ("ecc_bypass", True),
            ("executable", True),
        ],
    )
    def test_each_field_changes_hash(self, field: str, value: object) -> None:
        assert config_sha(_cfg()) != config_sha(_cfg(**{field: value}))

    def test_canonical_keys_sorted(self) -> None:
        keys = list(canonical_config(_cfg()).keys())
        assert keys == sorted(keys)


class TestValidation:
    def test_legal_config(self, space: ParamSpace) -> None:
        assert validate(_cfg(), space) == []
        assert is_legal(_cfg(), space)

    def test_bw_wait_non_sp_reports_r2(self, space: ParamSpace) -> None:
        v = validate(_cfg(architecture="bw_wait", mem_type="DP"), space)
        assert any(x.rule_id == "R2" for x in v)

    def test_below_min_width_reports_domain_and_r1(self, space: ParamSpace) -> None:
        v = validate(_cfg(bits=4), space)
        ids = {x.rule_id for x in v}
        assert "DOMAIN:bits" in ids
        assert "R1" in ids

    def test_unknown_mem_type_reports_domain(self, space: ParamSpace) -> None:
        v = validate(_cfg(mem_type="ZZ"), space)
        assert any(x.rule_id == "DOMAIN:mem_type" for x in v)
