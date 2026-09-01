from __future__ import annotations

import json

from ecc_gen.spec import EccConfig
from ecc_train.evaluate import evaluate_nn_copy
from ecc_train.rag import RagIndex, config_distance
from ecc_train.rag_gen.demos import build_demos


def _cfg(**over: object) -> EccConfig:
    base: dict[str, object] = {
        "words": 128, "bits": 64, "mem_type": "DP", "debug": False,
        "diagnostic": False, "architecture": "basic", "ecc_bypass": False,
        "executable": False,
    }
    base.update(over)
    return EccConfig(**base)


def test_distance_zero_for_identical() -> None:
    assert config_distance(_cfg(), _cfg()) == 0.0


def test_distance_is_width_dominant() -> None:
    a = _cfg(bits=8)
    assert config_distance(a, _cfg(bits=9)) < config_distance(a, _cfg(bits=512))


def test_retrieve_nearest_width() -> None:
    index = RagIndex([_cfg(bits=64), _cfg(bits=8), _cfg(bits=512)])
    assert index.nearest(_cfg(bits=10)).bits == 8


def test_perfect_when_query_present_in_train() -> None:
    index = RagIndex([_cfg(bits=64, words=128)])
    m = evaluate_nn_copy(index, [_cfg(bits=64, words=128)], "x")
    assert m.config_exact == 1.0
    assert m.encoder_match == 1.0


def test_width_mismatch_misses_encoder() -> None:
    # The core finding: a different-width nearest neighbour has the wrong encoder.
    index = RagIndex([_cfg(bits=64)])
    m = evaluate_nn_copy(index, [_cfg(bits=8)], "x")
    assert m.encoder_match == 0.0
    assert m.config_exact == 0.0
    assert 0.0 < m.field_accuracy < 1.0  # categorical fields can still match


def test_build_demos_are_k_labelled_nearest_first() -> None:
    # The real-RAG demos: k retrieved (NL, canonical JSON) pairs, nearest config first, each JSON
    # being that retrieved config's own correct answer.
    index = RagIndex([_cfg(bits=64), _cfg(bits=8), _cfg(bits=512)])
    demos = build_demos(index, _cfg(bits=10), k=2)
    assert len(demos) == 2
    nl0, json0 = demos[0]
    assert isinstance(nl0, str) and nl0 and isinstance(json0, str)
    assert json.loads(json0)["bits"] == 8  # nearest to bits=10, labelled with its own JSON
    assert json.loads(demos[1][1])["bits"] == 64  # second-nearest


def test_build_demos_k_capped_by_index_size() -> None:
    index = RagIndex([_cfg(bits=64)])
    assert len(build_demos(index, _cfg(bits=8), k=3)) == 1
