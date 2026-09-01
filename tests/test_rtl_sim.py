from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from ecc_gen.codes import hmatrix_for_bits
from ecc_gen.generate import generate_rtl
from ecc_gen.rtl import (
    render_decoder,
    render_decoder_param,
    render_encoder,
    render_encoder_param,
    render_testbench,
)
from ecc_gen.rtl.wrapper import decoder_module, encoder_module
from ecc_gen.spec import EccConfig, ParamSpace

pytestmark = pytest.mark.skipif(
    shutil.which("iverilog") is None, reason="iverilog not installed"
)


def _cfg(**over: object) -> EccConfig:
    base: dict[str, object] = {
        "words": 128, "bits": 32, "mem_type": "DP", "debug": False,
        "diagnostic": False, "architecture": "basic", "ecc_bypass": False,
        "executable": False,
    }
    base.update(over)
    return EccConfig(**base)


def _iverilog(cwd: Path, out: str, sources: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["iverilog", "-o", out, *sources],
        cwd=cwd, capture_output=True, text=True, timeout=120,
    )


class TestElaborate:
    @pytest.mark.parametrize("bits", [8, 32, 64])
    def test_encoder_decoder_elaborate(
        self, bits: int, space: ParamSpace, tmp_path: Path
    ) -> None:
        h = hmatrix_for_bits(bits, space)
        (tmp_path / "enc.v").write_text(render_encoder(h, encoder_module(bits)))
        (tmp_path / "dec.v").write_text(render_decoder(h, decoder_module(bits)))
        res = _iverilog(tmp_path, "out.vvp", ["enc.v", "dec.v"])
        assert res.returncode == 0, res.stderr

    def test_wrapper_variants_elaborate(self, space: ParamSpace, tmp_path: Path) -> None:
        variants = [
            _cfg(),
            _cfg(diagnostic=True),
            _cfg(ecc_bypass=True),
            _cfg(mem_type="SP", architecture="bw_wait"),
        ]
        for i, cfg in enumerate(variants):
            sub = tmp_path / f"c{i}"
            sub.mkdir()
            files = generate_rtl(cfg, space)
            for name, content in files.items():
                (sub / name).write_text(content)
            res = _iverilog(sub, "out.vvp", list(files))
            assert res.returncode == 0, (i, res.stderr)


class TestFunctional:
    @pytest.mark.parametrize("bits", [8, 10])
    def test_emitted_rtl_corrects_and_detects(
        self, bits: int, space: ParamSpace, tmp_path: Path
    ) -> None:
        # Proves the *emitted Verilog* (not just the Python model) is SECDED-correct:
        # every 1-bit error corrected, every 2-bit error detected, in simulation.
        h = hmatrix_for_bits(bits, space)
        (tmp_path / "enc.v").write_text(render_encoder(h, encoder_module(bits)))
        (tmp_path / "dec.v").write_text(render_decoder(h, decoder_module(bits)))
        (tmp_path / "tb.v").write_text(render_testbench(h))
        comp = _iverilog(tmp_path, "tb.vvp", ["tb.v", "enc.v", "dec.v"])
        assert comp.returncode == 0, comp.stderr
        run = subprocess.run(
            ["vvp", "tb.vvp"], cwd=tmp_path, capture_output=True, text=True, timeout=120
        )
        assert "SECDED_TB_PASS" in run.stdout, run.stdout + run.stderr
        assert "FAIL" not in run.stdout, run.stdout


class TestParamFunctional:
    @pytest.mark.parametrize("bits", [8, 10])
    def test_param_rtl_corrects_and_detects(
        self, bits: int, space: ParamSpace, tmp_path: Path
    ) -> None:
        # The L_param generate-loop form must be SECDED-correct in simulation too — it's
        # training data. Reuses the same testbench (same module names + ports).
        h = hmatrix_for_bits(bits, space)
        (tmp_path / "enc.v").write_text(render_encoder_param(h, encoder_module(bits)))
        (tmp_path / "dec.v").write_text(render_decoder_param(h, decoder_module(bits)))
        (tmp_path / "tb.v").write_text(render_testbench(h))
        comp = _iverilog(tmp_path, "tb.vvp", ["tb.v", "enc.v", "dec.v"])
        assert comp.returncode == 0, comp.stderr
        run = subprocess.run(
            ["vvp", "tb.vvp"], cwd=tmp_path, capture_output=True, text=True, timeout=120
        )
        assert "SECDED_TB_PASS" in run.stdout, run.stdout + run.stderr
