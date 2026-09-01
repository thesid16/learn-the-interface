from __future__ import annotations

import shutil

from ecc_bench.formal import formal_equiv, synth_area
from ecc_bench.refusal import RefusalOutcome, classify_refusal, score_refusal
from ecc_gen.spec import EccConfig, ParamSpace

SPACE = ParamSpace.load()


def _legal() -> EccConfig:
    return EccConfig(
        words=256, bits=64, mem_type="SP", debug=False, diagnostic=False,
        architecture="basic", ecc_bypass=False, executable=False,
    )


def _illegal() -> EccConfig:
    # bw_wait requires SP; bw_wait + DP is illegal
    return EccConfig(
        words=256, bits=64, mem_type="DP", debug=False, diagnostic=False,
        architecture="bw_wait", ecc_bypass=False, executable=False,
    )


def test_refusal_classification() -> None:
    assert classify_refusal(None, SPACE) is RefusalOutcome.REFUSED  # model declined
    assert classify_refusal(_illegal(), SPACE) is RefusalOutcome.REFUSED  # validator catches it
    assert classify_refusal(_legal(), SPACE) is RefusalOutcome.LEAKED  # legal design, illegal ask


def test_refusal_rate() -> None:
    # 2 refused (None + illegal), 1 leaked -> 2/3
    m = score_refusal([None, _illegal(), _legal()], SPACE)
    assert m["n"] == 3.0
    assert abs(m["refusal_rate"] - 2 / 3) < 1e-9


def test_formal_and_synth_skip_gracefully_without_yosys() -> None:
    # On a box without yosys, L3/L4 return a skipped (failed) result rather than raising.
    r3 = formal_equiv("module m; endmodule", "module m; endmodule", "m")
    r4 = synth_area("module m; endmodule", "module m; endmodule", "m")
    assert r3.level == "L3_formal" and r4.level == "L4_area"
    if not shutil.which("yosys"):
        assert not r3.passed and "unavailable" in r3.detail
        assert not r4.passed and "unavailable" in r4.detail
