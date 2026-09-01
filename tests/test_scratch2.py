from __future__ import annotations

from ecc_gen.spec import EccConfig, ParamSpace
from ecc_train.scratch2.data import build_pairs, corpus_texts
from ecc_train.scratch2.serialize import SEP, deserialize, field_order, serialize, serialize_text


def _cfg(**over: object) -> EccConfig:
    base: dict[str, object] = {
        "words": 128, "bits": 64, "mem_type": "DP", "debug": False,
        "diagnostic": False, "architecture": "basic", "ecc_bypass": False,
        "executable": False,
    }
    base.update(over)
    return EccConfig(**base)


def test_serialize_roundtrips(space: ParamSpace) -> None:
    cfg = _cfg(bits=976, words=2048, mem_type="DPREG", diagnostic=True, architecture="bw_wait")
    values = serialize(cfg, space)
    assert len(values) == 8
    assert deserialize(values, space) == cfg


def test_serialize_text_slot_count(space: ParamSpace) -> None:
    assert serialize_text(_cfg(), space).count(SEP) == len(field_order(space)) - 1


def test_deserialize_rejects_malformed(space: ParamSpace) -> None:
    assert deserialize(["1"] * 7, space) is None  # wrong slot count
    bad = serialize(_cfg(), space)
    bad[field_order(space).index("mem_type")] = "ZZ"  # invalid enum
    assert deserialize(bad, space) is None


def test_build_pairs_and_corpus(space: ParamSpace) -> None:
    pairs = build_pairs([_cfg(bits=8), _cfg(bits=512)], space, nl_per=3)
    assert len(pairs) == 6
    nl, values = pairs[0]
    assert "8" in nl and len(values) == 8
    assert any(SEP in t for t in corpus_texts([_cfg()], space, nl_per=2))
