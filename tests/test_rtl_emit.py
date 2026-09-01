from __future__ import annotations

import pytest

from ecc_gen.codes import hmatrix_for_bits
from ecc_gen.generate import IllegalConfigError, generate_design, generate_rtl
from ecc_gen.rtl import render_decoder, render_encoder, render_wrapper
from ecc_gen.spec import EccConfig, ParamSpace

PRODUCT_BITS = [8, 9, 10, 32, 64, 128, 257, 512]


def _cfg(**over: object) -> EccConfig:
    base: dict[str, object] = {
        "words": 128, "bits": 64, "mem_type": "DP", "debug": False,
        "diagnostic": False, "architecture": "basic", "ecc_bypass": False,
        "executable": False,
    }
    base.update(over)
    return EccConfig(**base)


class TestEncoderDecoder:
    @pytest.mark.parametrize("bits", PRODUCT_BITS)
    def test_encoder_structure(self, bits: int, space: ParamSpace) -> None:
        h = hmatrix_for_bits(bits, space)
        v = render_encoder(h, f"ecc_encoder_{bits}")
        assert f"module ecc_encoder_{bits} (" in v
        assert v.count("assign check_out[") == h.r  # one XOR reduction per check bit
        assert "{{" not in v and "None" not in v  # no unrendered template / stray values

    @pytest.mark.parametrize("bits", PRODUCT_BITS)
    def test_decoder_structure(self, bits: int, space: ParamSpace) -> None:
        h = hmatrix_for_bits(bits, space)
        v = render_decoder(h, f"ecc_decoder_{bits}")
        assert f"module ecc_decoder_{bits} (" in v
        assert v.count("assign data_out[") == h.k  # one corrected bit per data bit
        assert v.count("assign syndrome[") == h.r
        assert "{{" not in v

    @pytest.mark.parametrize("bits", [8, 64, 512])
    def test_deterministic(self, bits: int, space: ParamSpace) -> None:
        h = hmatrix_for_bits(bits, space)
        assert render_encoder(h) == render_encoder(h)
        assert render_decoder(h) == render_decoder(h)


class TestWrapper:
    def test_basic(self, space: ParamSpace) -> None:
        v = render_wrapper(_cfg(), space)
        assert "module ecc_wrapper (" in v
        assert "ecc_encoder_64 u_enc" in v
        assert "ecc_decoder_64 u_dec" in v
        assert "assign rdata = dec_data;" in v
        assert "{{" not in v

    def test_diagnostic_exposes_syndrome(self, space: ParamSpace) -> None:
        v = render_wrapper(_cfg(diagnostic=True), space)
        assert "assign sec      = dec_sec;" in v
        assert "assign ded      = dec_ded;" in v
        assert "assign syndrome = dec_synd;" in v

    def test_no_diagnostic_no_syndrome_assign(self, space: ParamSpace) -> None:
        assert "assign syndrome = dec_synd;" not in render_wrapper(_cfg(diagnostic=False), space)

    def test_ecc_bypass_routes_raw(self, space: ParamSpace) -> None:
        v = render_wrapper(_cfg(ecc_bypass=True), space)
        assert "ecc_bypass: raw read" in v

    def test_bw_wait_marks_todo(self, space: ParamSpace) -> None:
        v = render_wrapper(_cfg(mem_type="SP", architecture="bw_wait"), space)
        assert "TODO: bw_wait" in v


class TestGenerate:
    def test_fileset(self, space: ParamSpace) -> None:
        d = generate_design(_cfg(bits=32), space)
        assert {
            "encoder32.v", "decoder32.v", "wrapper.v", "tb.v", "synth/synth.ys", "manifest.json"
        } <= set(d.files)
        assert "ref_model.c" not in d.files  # executable defaults off
        assert len(d.config_sha) == 64

    def test_executable_adds_c_reference_model(self, space: ParamSpace) -> None:
        assert "ref_model.c" in generate_design(_cfg(bits=8, executable=True), space).files

    def test_refuses_illegal_config(self, space: ParamSpace) -> None:
        with pytest.raises(IllegalConfigError, match="R2"):
            generate_rtl(_cfg(architecture="bw_wait", mem_type="DP"), space)
