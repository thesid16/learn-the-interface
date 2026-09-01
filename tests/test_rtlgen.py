from __future__ import annotations

import json

from ecc_data.representations import Level, emit
from ecc_gen.spec import EccConfig, ParamSpace
from ecc_train.rtlgen.prompt import Verdict, build_msgs, classify, extract_rtl

SPACE = ParamSpace.load()


def _cfg(bits: int) -> EccConfig:
    return EccConfig(
        words=256, bits=bits, mem_type="SP", debug=False, diagnostic=False,
        architecture="basic", ecc_bypass=False, executable=False,
    )


def test_truncation_dominates_even_when_rtl_would_pass() -> None:
    # RQ5's load-bearing rule: a truncated generation is NEVER judged correct/incorrect.
    assert classify(truncated=True, extracted=True, l1_ok=True, l2_ok=True) is Verdict.TRUNCATED
    assert classify(truncated=True, extracted=False, l1_ok=False, l2_ok=False) is Verdict.TRUNCATED


def test_classify_non_truncated_ladder() -> None:
    assert classify(False, extracted=False, l1_ok=False, l2_ok=False) is Verdict.MALFORMED
    assert classify(False, extracted=True, l1_ok=False, l2_ok=False) is Verdict.L1_FAIL
    assert classify(False, extracted=True, l1_ok=True, l2_ok=False) is Verdict.L2_FAIL
    assert classify(False, extracted=True, l1_ok=True, l2_ok=True) is Verdict.PASS


def test_extract_rtl_pulls_both_modules_from_golden() -> None:
    raw = emit(_cfg(8), SPACE, Level.L_RAW)
    got = extract_rtl(raw, 8)
    assert got is not None
    enc, dec = got
    assert "module ecc_encoder_8" in enc and "endmodule" in enc
    assert "module ecc_decoder_8" in dec and "endmodule" in dec


def test_extract_rtl_missing_module_is_none() -> None:
    assert extract_rtl("module something_else; endmodule", 8) is None
    # right encoder but no decoder -> still None (verifier needs both)
    enc_only = emit(_cfg(8), SPACE, Level.L_RAW).split("module ecc_decoder_8")[0]
    assert extract_rtl(enc_only, 8) is None


def test_build_msgs_shape_and_level_target() -> None:
    msgs = build_msgs(_cfg(64), SPACE, Level.L_CFG)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    json.loads(msgs[2]["content"])  # L_cfg demo target is valid JSON
    assert "data_bits=64" in msgs[3]["content"]  # the query spec carries the width
    raw_msgs = build_msgs(_cfg(64), SPACE, Level.L_RAW)
    assert "module ecc_encoder_8" in raw_msgs[2]["content"]  # L_raw demo is flat Verilog


def test_build_msgs_no_demo_for_trained_model() -> None:
    # a LoRA-SFT'd model is prompted without the 1-shot demo (system + query only)
    msgs = build_msgs(_cfg(64), SPACE, Level.L_HMATRIX, shot=False)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "data_bits=64" in msgs[1]["content"]


def test_l_hmatrix_target_round_trips() -> None:
    # the SFT target emit(cfg, L_HMATRIX) must be parseable back into a valid H-matrix
    payload = json.loads(emit(_cfg(64), SPACE, Level.L_HMATRIX))
    cols = tuple(int(c) for c in payload["h_columns"])
    assert len(cols) == 64 + (len(cols) - 64) and len(cols) > 64  # n = k + r, r > 0
