from __future__ import annotations

from ecc_gen.spec import EccConfig, ParamSpace
from ecc_train.scratch.data import build_pairs, parse_config, target_text


def _cfg(**over: object) -> EccConfig:
    base: dict[str, object] = {
        "words": 128, "bits": 64, "mem_type": "DP", "debug": False,
        "diagnostic": False, "architecture": "basic", "ecc_bypass": False,
        "executable": False,
    }
    base.update(over)
    return EccConfig(**base)


def test_target_text_roundtrips(space: ParamSpace) -> None:
    cfg = _cfg(bits=64)
    assert parse_config(target_text(cfg), space) == cfg


def test_build_pairs_mentions_width(space: ParamSpace) -> None:
    pairs = build_pairs([_cfg(bits=8), _cfg(bits=512)], nl_per=2)
    assert len(pairs) == 4
    assert "8" in pairs[0][0]  # variant 0 of the 8-bit config
    assert "512" in pairs[2][0]  # variant 0 of the 512-bit config


def test_parse_rejects_malformed(space: ParamSpace) -> None:
    assert parse_config("not json", space) is None
    assert parse_config('{"bits": 64}', space) is None  # missing the other 7 fields
