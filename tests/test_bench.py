from __future__ import annotations

import re
import shutil

import pytest

from ecc_bench import module_names, verify_secded_rtl
from ecc_gen.codes import hmatrix_for_bits
from ecc_gen.rtl import render_decoder, render_encoder
from ecc_gen.spec import ParamSpace

pytestmark = pytest.mark.skipif(
    shutil.which("iverilog") is None, reason="iverilog not installed"
)


@pytest.mark.parametrize("bits", [8, 10, 32])
def test_golden_design_passes(bits: int, space: ParamSpace) -> None:
    h = hmatrix_for_bits(bits, space)
    enc_mod, dec_mod = module_names(bits)
    verdict = verify_secded_rtl(
        render_encoder(h, enc_mod), render_decoder(h, dec_mod), h, run_lint=False
    )
    assert verdict.passed, [(lv.level, lv.detail) for lv in verdict.levels]
    l1 = verdict.get("L1_elaborate")
    l2 = verdict.get("L2_faultinj")
    assert l1 is not None and l1.passed
    assert l2 is not None and l2.passed


def test_broken_encoder_elaborates_but_fails_faultinj(space: ParamSpace) -> None:
    # Drop one parity term: still valid Verilog (elaborates), but the check bits are wrong,
    # so the fault-injection sweep flags phantom errors -> L2 must fail.
    h = hmatrix_for_bits(8, space)
    enc_mod, dec_mod = module_names(8)
    good_enc = render_encoder(h, enc_mod)
    broken_enc = re.sub(r" \^ data_in\[\d+\]", "", good_enc, count=1)
    assert broken_enc != good_enc

    verdict = verify_secded_rtl(broken_enc, render_decoder(h, dec_mod), h, run_lint=False)
    l1 = verdict.get("L1_elaborate")
    l2 = verdict.get("L2_faultinj")
    assert l1 is not None and l1.passed  # syntactically fine
    assert l2 is not None and not l2.passed  # functionally broken
    assert not verdict.passed
