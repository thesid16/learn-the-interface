from __future__ import annotations

from ecc_data import leakage
from ecc_data.mutate import mutate_design
from ecc_data.nl import nl_variants
from ecc_data.sampler import sample_configs, sample_illegal
from ecc_data.tokenizer_study import proxy_tokens, representation_token_counts
from ecc_data.underspec import underspecify
from ecc_gen.generate import generate_rtl
from ecc_gen.spec import EccConfig, ParamSpace, config_sha, is_legal


def _cfg(**over: object) -> EccConfig:
    base: dict[str, object] = {
        "words": 1024, "bits": 32, "mem_type": "SP", "debug": False,
        "diagnostic": False, "architecture": "basic", "ecc_bypass": False,
        "executable": False,
    }
    base.update(over)
    return EccConfig(**base)


class TestSampler:
    def test_legal_deterministic_distinct(self, space: ParamSpace) -> None:
        kw = {"n": 50, "seed": 1, "bits_pool": [16, 17, 33, 100], "words_range": (16, 65536)}
        a = sample_configs(space, **kw)  # type: ignore[arg-type]
        b = sample_configs(space, **kw)  # type: ignore[arg-type]
        assert [config_sha(c) for c in a] == [config_sha(c) for c in b]
        assert len(a) == 50
        assert all(is_legal(c, space) for c in a)
        assert len({config_sha(c) for c in a}) == 50

    def test_illegal_are_illegal(self, space: ParamSpace) -> None:
        cfgs = sample_illegal(space, n=20, seed=2, bits_pool=[64, 128], words_range=(16, 4096))
        assert len(cfgs) == 20
        assert all(not is_legal(c, space) for c in cfgs)


class TestNL:
    def test_deterministic_distinct_variants(self, space: ParamSpace) -> None:
        cfg = _cfg(bits=64, architecture="bw_wait", diagnostic=True)
        v = nl_variants(cfg, 3)
        assert len(v) == 3 and len(set(v)) == 3
        assert nl_variants(cfg, 3) == v
        assert "64" in " ".join(v)


class TestUnderspec:
    def test_drops_and_preserves_answer(self, space: ParamSpace) -> None:
        cfg = _cfg()
        u = underspecify(cfg, 2, 0)
        assert len(u["missing"]) == 2
        assert set(u["given"]) | set(u["missing"]) == set(cfg.model_dump())
        assert u["answer"] == cfg.model_dump()


class TestMutate:
    def test_produces_broken_fixed_pair(self, space: ParamSpace) -> None:
        m = mutate_design(generate_rtl(_cfg(), space), seed=0)
        assert m is not None
        assert m["broken"] != m["fixed"]


class TestTokenizer:
    def test_proxy_counts_operators(self) -> None:
        assert proxy_tokens("a ^ b;") == 4

    def test_ordering(self, space: ParamSpace) -> None:
        c = representation_token_counts(_cfg(bits=512), space)
        assert c["L_raw"] > c["L_param"] > c["L_cfg"]


class TestLeakage:
    def test_config_hash_overlap(self) -> None:
        assert leakage.config_hash_overlap({"a", "b"}, {"b", "c"}) == 1
        assert leakage.config_hash_overlap({"a"}, {"z"}) == 0

    def test_near_dup_extremes(self) -> None:
        same = "module foo bar baz qux quux corge end"
        assert leakage.near_dup_rate([same], [same], 0.8) == 1.0
        a = ["aaaa bbbb cccc dddd eeee"]
        b = ["zzzz yyyy xxxx wwww vvvv"]
        assert leakage.near_dup_rate(a, b, 0.8) == 0.0
